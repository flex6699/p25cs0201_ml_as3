# Superseded first run (kept for transparency)

These are the numbers and figures from the first complete run, before two
experiments were redesigned (see the report, "Protocol notes and limitations"):

* Q2(c) used a block-shuffle sweep (replaced by area-matched centre/border occlusion).
* Q3(b) used additive Gaussian noise, sigma = 0.25 (replaced by 16x16 random masking),
  and the autoencoders had a lighter decoder.
* Q4 used the denoising-autoencoder code as its fixed representation
  (replaced by the representation with the best validation probe accuracy).

Q1 and Q2(a,b) are unchanged between the two runs. The final results are in ../results/.
Checkpoints are not included.
