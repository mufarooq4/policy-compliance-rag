/*
 * Page backdrop: the Data Pixel Arc horizon with the Aurora Background sky over it.
 * Mounted once, fixed behind the Gradio app, so every panel floats over the same scene.
 *
 * Aurora: port of AuroraBackground (aurora-background.tsx) with showRadialGradient = true, in its dark variant.
 * Its markup was  <div class="absolute inset-0 overflow-hidden"><div class="...aurora layer..."/></div>;
 * the Tailwind arbitrary values now live in theme.css as .aurora-clip / .aurora-layer.
 */
(function () {
  "use strict";

  function keepDark() {
    document.documentElement.classList.add("dark");
    document.body.classList.add("dark");
  }

  function mount() {
    keepDark();
    new MutationObserver(function () {
      if (!document.body.classList.contains("dark")) document.body.classList.add("dark");
    }).observe(document.body, { attributes: true, attributeFilter: ["class"] });

    if (document.getElementById("ds-backdrop")) return;
    var frame = document.createElement("div");
    frame.id = "ds-backdrop";
    frame.className = "shader-frame";
    frame.setAttribute("aria-hidden", "true");
    document.body.insertBefore(frame, document.body.firstChild);

    /* <PredictiveArcCanvas variant="data-pixel" mode="dark" speed={1.00} hue={0} saturation={1.00} brightness={0.55} />
       brightness lowered from 1.00 so the horizon reads as background light, not a spotlight behind the text */
    window.ThreeUIDataPixelArc.mount(frame, { mode: "dark", speed: 1.0, hue: 0, saturation: 1.0, brightness: 0.55 });

    var clip = document.createElement("div");
    clip.className = "aurora-clip";
    var layer = document.createElement("div");
    layer.className = "aurora-layer aurora-layer--radial";
    clip.appendChild(layer);
    frame.appendChild(clip);

    var veil = document.createElement("div");
    veil.className = "backdrop-veil";
    frame.appendChild(veil);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount, { once: true });
  else mount();
})();
