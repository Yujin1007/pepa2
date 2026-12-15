## Unsupervised Adaptation of Amortized Posterior Inference under Prior Distribution Shift

This repository implements PEPA2 (Posterior--Estimation, Prior--Adaptation and Posterior--Adaptation), developed as a course project for Probabilistic Machine Learning (CS6786). It is forked from bayesflow-org/self-consistency-real; we kept only the experiments relevant to our project and added our PEPA2 implementation on top.
## Introduction
  Amortized Bayesian inference produces fast posterior estimates, but a pretrained estimator carries its training prior and becomes biased when the latent population shifts. We study adaptation under this prior shift when the target prior is unknown and only unlabeled target observations are available. We propose PEPA2, a three-stage framework that uses the source posterior to guide target prior estimation via neural empirical Bayes, then adapts the posterior with Bayesian self-consistency under the fitted prior. On both a multivariate Gaussian benchmark and an image deblurring task, we find that prior and posterior adaptation are complementary: neither alone recovers the target posterior, but together they consistently outperform single-stage baselines.


## Authors

Yujin Kim, Katherine Wu

## Instructions
 
 1. All the experiments are in the directory `experiments`:
    
*   `multivariate_normal`: Multivariate normal model
*   `image_denoising`: Bayesian deblurring/denoising of MNIST images; on this branch, PEPA2 (posterior estimation → prior adaptation → posterior adaptation) and baselines for transferring from source digits 0/3/6/9 to target digit 8

2. There are specific instructions within each experiment in the files `README.md` to run the experiments and to do inference.

