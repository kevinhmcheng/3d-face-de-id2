\# 3D Face De-Identification With Preserving Multi-Facial Attributes: A Benchmark. IEEE Transactions on Biometrics, Behavior, and Identity Science. \[1-3]



This package provides the implementation codes for reproducing the exact experimental results presented in this paper \[1-3].



This package is tested using a computer system: with Ubuntu 18.04.6 LTS and Pytorch 1.11.0.





\## Detail steps:

\### 1. Download BUFE3D Dataset and StarGAN pre-trained models.
- Download the BUFE3D dataset from the original weblink \[4].
- Download the pre-trained StarGAN\_celeba\_128 models (200000-D.ckpt and 200000-G.ckpt) from the original weblink \[5] and put them in "GAN/".



\### 2. 2D/3D Image Pre-processing
- Edit the variable 'datapath' in "matlab/preprocess\_images.m" according to the directories of the downloaded dataset.
- Execute "matlab/preprocess\_images.m". This step generates the "Data" folder.



\### 3. Classification, De-identification and Evaluation
- Execute "./main.sh"
- 3a.Train/Test Classification Models for Biometric, Expression, Gender and Ethnicity Recognition. This step generates the "task" folder.
- 3b.Train the De-identification Models. The AE/GAN backbone is adopted from \[6] and \[7] respectively. This step generates the "AE/constraint-2D", "AE/constraint-Depth", "GAN/constraint-2D", "GAN/constraint-Depth" folders.
- 3c.Test the De-identification Performance with the Classification Models.







\## References

\- \[1] Yang Liu, Kevin H. M. Cheng, Marko Savic, Haoyu Chen, Zitong Yu, and Guoying Zhao. 3D Face De-Identification With Preserving Multi-Facial Attributes: A Benchmark. IEEE Transactions on Biometrics, Behavior, and Identity Science, 2025.

\- \[2] Kevin H. M. Cheng, Yang Liu, Marko Savic, Haoyu Chen, Zitong Yu, and Guoying Zhao. Surrogate Face: De-Identification with Preserving Multi-Facial Attributes. Available at SSRN 4772694.
- \[3] Kevin H. M. Cheng, Zitong Yu, Haoyu Chen, and Guoying Zhao. Benchmarking 3D Face De-identification with Preserving Facial Attibutes. In International Conference on Image Processing (ICIP), 2022.
- \[4] https://www.cs.binghamton.edu/~lijun/Research/3DFE/3DFE\_Analysis.html
- \[5] https://github.com/yunjey/stargan
- \[6]] V. Mirjalili, S. Raschka, A. Namboodiri and A. Ross. Semi-adversarial networks: Convolutional autoencoders for imparting privacy to face images. International Conference on Biometrics (ICB), 2018.
- \[7] Y. Choi, M. Choi, M. Kim, J.W. Ha, S. Kim and J. Choo. Stargan: Unified generative adversarial networks for multi-domain image-to-image translation. In IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2018.

