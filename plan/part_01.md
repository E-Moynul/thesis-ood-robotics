# Research Plan — Part 1: Foundations, Taxonomy & Baselines

**Thesis Focus:** Latent Feature Space Uncertainty Estimation for Out-of-Distribution (OOD) Robot Learning and Perception

| ধাপ / মডিউল | মূল বিষয়বস্তু ও ডেলিভারেবল | রিসোর্স ও লিংক |
| :--- | :--- | :--- |
| **১. বেসিক ফাউন্ডেশন ও ৬টি মেট্রিক (থিওরি + কোড)** | OOD Detection বনাম Confidence Calibration, Aleatoric বনাম Epistemic Uncertainty, Logit-space সীমাবদ্ধতা (Shift-Invariance ও ReLU Geometric Trap)। ৬টি মূল মেথড/মেট্রিক (**MSP + Temperature Scaling, Energy Score, MC Dropout, ECE, Brier Score, NLL**)-এর গাণিতিক তত্ত্ব, সিন্থেটিক PyTorch ভেরিফিকেশন কোড ও ডকুমেন্টেশন। | `01_foundations_and_metrics.md`, `6_methods.ipynb` |
| **২. `OpenOOD` ট্যাক্সোনমি ও ফ্রেমওয়ার্ক স্টাডি** | Post-hoc Logit-based বনাম Latent Feature Space মেথডগুলোর (**Mahalanobis Distance, Deep KNN, ViM**) তুলনামূলক কাঠামো, বেঞ্চমার্ক প্রোটোকল এবং মূল্যায়ন মেট্রিক (`AUROC`, `FPR95`, `AUPR`) বিশ্লেষণ। | <a href="https://github.com/Jingkang50/OpenOOD" target="_blank" rel="noopener noreferrer">OpenOOD GitHub Repository</a> |
| **৩. *Perceive With Confidence (PwC)* পেপার বিশ্লেষণ** | রোবটিক্স পারসেপশনে Conformal Prediction ও অনিশ্চয়তা পরিমাপের পদ্ধতি, এক্সপেরিমেন্টাল সেটআপ, সীমাবদ্ধতা এবং থিসিসের জন্য সুনির্দিষ্ট রিসার্চ গ্যাপ নির্ধারণ। | <a href="https://proceedings.mlr.press/v270/dixit25a.html" target="_blank" rel="noopener noreferrer">Perceive With Confidence (PwC) Paper</a> |
| **৪. আসল মডেলে `OpenOOD` বেসলাইন এক্সপেরিমেন্ট** | প্রি-ট্রেইনড ভিশন মডেল ও স্ট্যান্ডার্ড ID/OOD ডেটাসেটে `OpenOOD` চালিয়ে Logit-based বনাম Latent Feature Space বেসলাইনের `AUROC`, `FPR95` এবং ইনফারেন্স ল্যাটেন্সি বেঞ্চমার্কিং। | <a href="https://github.com/Jingkang50/OpenOOD" target="_blank" rel="noopener noreferrer">OpenOOD GitHub Repository</a> |
| **৫. রিসার্চ ওয়ার্কফ্লো ও ডকুমেন্টেশন সেটআপ** | রিপোজিটরি কাঠামো (`GitHub`), লিটারেচার ম্যানেজমেন্ট (`Zotero`), নোট সিন্থেসিস (`NotebookLM`) এবং রিপ্রোডিউসিবল Markdown ডকুমেন্টেশন। | `notes/basic_installations.md`, `notes/basic_tips.md` |

---

## Key References (Part 1)

* **OpenOOD Framework:** Yang et al. (NeurIPS 2022) & Zhang et al. (OpenOOD v1.5) — <a href="https://github.com/Jingkang50/OpenOOD" target="_blank" rel="noopener noreferrer">GitHub: Jingkang50/OpenOOD</a>
* **Perceive With Confidence (PwC):** <a href="https://proceedings.mlr.press/v270/dixit25a.html" target="_blank" rel="noopener noreferrer">Paper Link (PMLR v270)</a>
* **MSP:** Hendrycks & Gimpel (ICLR 2017) — *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*
* **Energy Score:** Liu et al. (NeurIPS 2020) — *Energy-based Out-of-distribution Detection*
* **MC Dropout:** Gal & Ghahramani (ICML 2016) — *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*
* **Calibration & ECE:** Guo et al. (ICML 2017) — *On Calibration of Modern Neural Networks*