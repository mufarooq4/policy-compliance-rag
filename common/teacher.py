"""Teacher LLM used only to CREATE data (Phase 1 toy data, eval candidates, SFT targets, LLM-judge).

backend="local": a larger open model (default Qwen2.5-7B-Instruct, 4-bit) on a spare GPU.
backend="api":   any OpenAI-compatible endpoint (Groq, OpenRouter, Together, OpenAI...) - much faster.
"""
import concurrent.futures as cf
import time

import torch


class Teacher:
    def __init__(self, backend="local", model_name="Qwen/Qwen2.5-7B-Instruct", device="cuda:0",
                 api_base=None, api_key=None, api_model=None, batch_size=8):
        self.backend, self.batch_size = backend, batch_size
        if backend == "local":
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            gpu = int(str(device).split(":")[-1]) if "cuda" in str(device) else 0
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb, dtype=torch.float16, device_map={"": gpu})
            self.model.eval()
            self.device = f"cuda:{gpu}"
        else:
            import requests  # noqa: F401
            self.api_base, self.api_key, self.api_model = api_base.rstrip("/"), api_key, api_model

    # ------------------------------------------------------------------ public
    def chat(self, conversations, max_new_tokens=512, temperature=0.7, desc="teacher"):
        """conversations: list of message lists. Returns list of strings (same order)."""
        if not conversations:
            return []
        if self.backend == "local":
            return self._chat_local(conversations, max_new_tokens, temperature, desc)
        return self._chat_api(conversations, max_new_tokens, temperature)

    # ------------------------------------------------------------------ local HF generation
    @torch.no_grad()
    def _chat_local(self, convs, max_new_tokens, temperature, desc):
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # length-bucketing = less padding
        out = [None] * len(prompts)
        t0 = time.time()
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                gen_kwargs.update(do_sample=False)
            gen = self.model.generate(**enc, **gen_kwargs)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, t in zip(idx, texts):
                out[i] = t.strip()
            done = min(b + self.batch_size, len(order))
            if (b // self.batch_size) % 5 == 0 or done == len(order):
                print(f"  [{desc}] {done}/{len(order)}  ({time.time() - t0:.0f}s)")
        return out

    # ------------------------------------------------------------------ OpenAI-compatible API
    def _one_api(self, conv, max_new_tokens, temperature):
        import requests
        for attempt in range(6):
            try:
                r = requests.post(f"{self.api_base}/chat/completions",
                                  headers={"Authorization": f"Bearer {self.api_key}"},
                                  json={"model": self.api_model, "messages": conv, "max_tokens": max_new_tokens,
                                        "temperature": temperature}, timeout=120)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    print("  [api] failed:", e)
                time.sleep(2 ** attempt)
        return ""

    def _chat_api(self, convs, max_new_tokens, temperature):
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            return list(ex.map(lambda c: self._one_api(c, max_new_tokens, temperature), convs))

    def release(self):
        if self.backend == "local":
            del self.model
            torch.cuda.empty_cache()
