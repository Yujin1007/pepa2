# Image Denoising Experiment

There are two types of files. Those with *blur* at the end correspond to the case when the simulated images are blurry to cause prior misspecification 
to the real MNIST images. 

## Steps to follow - 

1. Train the *prior_gen_zero.py* or *prior_blur.py* and then rum the corresponding *sim_data.py* to get the simulated data for training NPLE.
2. Once the data is simulated, run *nple.py* and *nple_sc.py* files.
3. Use plots and metrics.
