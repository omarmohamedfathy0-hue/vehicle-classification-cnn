# Vehicle deployment evaluation update

On December 31, 2026, all **802 reconstructed held-out test images** were evaluated with the saved AI Studio **MobileNetV3 Small plus multinomial logistic regression baseline**. It scored **788/802 (98.25%)**, with macro F1 **0.9820**.

This result belongs to the deployed seven-class baseline. **It does not evaluate or reproduce the original vehicle CNN experiment.** The trained original CNN checkpoint remains unavailable.

The historical baseline split was reconstructed from checked source archives, and the deployed weights were checked by SHA-256. The resulting confusion matrix matched the previous baseline evaluation exactly. No exact RGB overlap remained across train, validation and test under the historical exact-RGB/identical-dHash deduplication rules. Those checks do not guarantee separation by vehicle, capture session or source.

The test set was previously evaluated. This is a reproduction result rather than an unseen-source benchmark. The original CNN training workflow remains incomplete.

See [aggregate metrics, split audit and fingerprints](evaluation.json). Images, archive member names and model weights are excluded.
