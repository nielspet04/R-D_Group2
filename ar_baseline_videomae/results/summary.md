             run               changes  verb_top1  noun_top1  action_top1  d_action  verb_top5  noun_top5  action_top5 from  verb_freq  verb_mid  verb_rare  noun_freq  noun_mid  noun_rare
ar_videomae_full            (baseline)      58.36      38.31        28.38      0.00      83.79      62.66        46.62 eval       60.6       3.4        0.0       42.0      12.0        0.0
        exp_attn             head=attn      59.03      38.98        28.99      0.62      84.11      64.24        47.84 eval       61.3       3.4        0.0       42.6      14.0        0.0
  exp_aug_strong aug=strong; mixup=0.2      59.13      39.61        29.64      1.26      83.93      63.61        47.56 eval       61.3       5.3        0.0       43.6      10.2        0.0
 exp_longtail_la        loss=logit_adj      25.81      27.07        12.36    -16.01      37.81      42.28        18.40 eval       25.9      25.2        4.2       28.6      18.7        6.5
