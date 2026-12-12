# Failure cases (QLoRA r8 + RAG)

## Q021: citation_error (wrong clause)
**Q:** Can I get a warranty claim for my Logitech keyboard that I bought last week in the United States?

**Gold:** Yes | gold chunk `LogitechHardwareWarranty_Chunk1` | retrieved: ['LogitechHardwareWarranty_Chunk2', 'LogitechHardwareWarranty_Chunk9', 'LogitechHardwareWarranty_Chunk1', 'LogitechHardwareWarranty_Chunk3']

**Pred:** Yes | cited ['LogitechHardwareWarranty_Chunk2'] | conf 0.81

**Answer:** Yes, you can start the process by visiting support.logi.com where you will find a wide range of Support and FAQ pages with valuable technical assistance [LogitechHardwareWarranty_Chunk2].

**Gold answer:** The warranty covers your Logitech keyboard from the date of purchase in the United States.

## Q007: false_refusal: similarity threshold
**Q:** Can I request a refund to my Citibank account if I have an active account with some balance?

**Gold:** Yes | gold chunk `DarazRefundPolicy_Chunk5` | retrieved: ['DarazRefundPolicy_Chunk5', 'SteamRefundPolicy_Chunk8', 'AppleCanadaSalesRefundPolicy_Chunk4', 'SteamSubscriberAgreement_Chunk22']

**Pred:** Insufficient evidence | cited [] | conf 0.70

**Answer:** I could not find this in the provided policies.

**Gold answer:** Yes, you can request a refund to your Citibank account if it is active and has some balance.

## Q001: missed_exception
**Q:** Can I get a refund for a bundle that includes a game and some DLC, where I've played the game for 1.5 hours but haven't used the DLC at all?

**Gold:** Conditional | gold chunk `SteamRefundPolicy_Chunk9` | retrieved: ['SteamRefundPolicy_Chunk3', 'SteamRefundPolicy_Chunk9', 'SteamRefundPolicy_Chunk1', 'SteamRefundPolicy_Chunk6']

**Pred:** No | cited ['SteamRefundPolicy_Chunk9'] | conf 0.80

**Answer:** No, because the combined usage time for all items in the bundle is greater than two hours [SteamRefundPolicy_Chunk9].

**Gold answer:** You can get a refund for the bundle, but only if the combined usage time for all items in the bundle is less than two hours.

## Q022: retrieval_miss
**Q:** Am I eligible to keep my login session active without entering my password every time I visit GitHub?

**Gold:** Yes | gold chunk `GithubPrivacyStatement_Chunk30` | retrieved: ['GithubPrivacyStatement_Chunk25', 'GithubTermsOfService_Chunk23', 'GithubTermsOfService_Chunk69', 'GithubTermsOfService_Chunk22']

**Pred:** Insufficient evidence | cited [] | conf 0.74

**Answer:** I could not find this in the provided policies.

**Gold answer:** GitHub uses cookies to keep you logged in.
