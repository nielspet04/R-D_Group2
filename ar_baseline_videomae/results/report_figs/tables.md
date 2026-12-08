## Table 1: main results (validation, %)
                    Run  Verb@1  Noun@1  Action@1  dAction@1  Action@5
               Baseline   58.36   38.31     28.38       0.00     46.62
      Attention pooling   59.03   38.98     28.99       0.62     47.84
     Strong aug + mixup   59.13   39.61     29.64       1.26     47.56
 Long-tail loss (tau=1)   25.81   27.07     12.36     -16.01     18.40
Ensemble (aug. + attn.)   59.69   40.46     30.55       2.17     49.66

## Table 2: by class frequency + mean-class recall
                    Run  Verb freq  Verb mid  Verb rare  Noun freq  Noun mid  Noun rare  Verb mean-class recall  Noun mean-class recall
               Baseline       60.6       3.4        0.0       42.0      12.0        0.0                    23.2                    20.5
      Attention pooling       61.3       3.4        0.0       42.6      14.0        0.0                    22.7                    20.7
     Strong aug + mixup       61.3       5.3        0.0       43.6      10.2        0.0                    24.2                    21.2
 Long-tail loss (tau=1)       25.9      25.2        4.2       28.6      18.7        6.5                    24.6                    17.4
Ensemble (aug. + attn.)       61.9       3.8        0.0       44.4      12.0        0.0                    23.5                    21.4
