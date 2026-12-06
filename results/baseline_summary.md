# Baseline summary (TF-IDF + LR/SVM, re-run 4 Dec 2026 on the frozen splits)

Generated from `results/results.csv`; macro-F1 in %, `subset == all`. Regenerate after adding rows.

## BGL, chronological split C, line level (compare Table 10)

```
task        alert       component       severity      
view           m7   raw        m7   raw       m7   raw
model                                                 
char-lr      54.9  51.4      88.5  88.4     80.7  78.1
char-lr+cw   48.2   NaN      90.7   NaN     70.3   NaN
char-svm     54.8  58.0      91.5  89.3     81.1  78.6
char-svm+cw  48.8   NaN      90.3   NaN     68.0   NaN
word-lr      55.9  52.3      87.5  88.7     71.4  65.7
word-svm     59.5  55.9      91.8  89.7     76.4  69.3
```

## BGL, template-disjoint T_s0-4, line level, M7: mean ± sd [min-max] over 5 seeds

```
task                            alert                 component                  severity
model                                                                                    
char-lr      54.3 ± 27.8  [18.4-80.0]  76.8 ± 13.8  [63.8-99.5]  69.0 ± 22.8  [37.7-95.0]
char-lr+cw   61.1 ± 16.9  [35.1-79.9]  79.1 ± 11.7  [69.1-98.6]  66.8 ± 14.0  [49.7-82.5]
char-svm     68.8 ± 16.2  [44.1-80.0]  80.1 ± 12.6  [68.1-99.5]  65.7 ± 26.2  [38.1-95.0]
char-svm+cw  67.0 ± 19.5  [35.8-80.0]  75.6 ± 15.5  [55.5-98.6]  72.5 ± 18.1  [49.7-95.7]
word-lr      62.3 ± 24.4  [32.8-80.0]   78.1 ± 8.6  [64.5-86.7]  69.9 ± 23.7  [37.7-99.1]
word-lr+cw   60.7 ± 15.7  [35.1-76.7]   80.8 ± 5.0  [73.9-85.6]  71.7 ± 12.8  [49.7-82.7]
word-svm     68.8 ± 16.4  [44.0-80.0]   78.2 ± 8.7  [68.7-87.3]  74.2 ± 22.7  [37.7-99.1]
word-svm+cw  65.4 ± 15.1  [44.2-80.0]  83.8 ± 10.4  [71.6-99.4]  70.5 ± 19.0  [37.7-84.1]
```

## BGL, template-disjoint T_s0-4, type level, M7: mean ± sd [min-max] over 5 seeds

```
task                            alert                 component                  severity
model                                                                                    
char-lr      54.5 ± 27.3  [19.9-79.9]  77.6 ± 17.6  [49.6-98.5]  71.8 ± 12.2  [53.8-86.1]
char-lr+cw   65.8 ± 16.7  [40.1-79.9]   77.1 ± 9.6  [65.1-91.8]  68.5 ± 14.8  [43.0-81.4]
char-svm     68.8 ± 16.3  [44.2-80.0]  81.4 ± 12.2  [64.8-98.4]  73.7 ± 16.4  [53.7-97.1]
char-svm+cw  68.0 ± 17.7  [40.5-80.0]   77.8 ± 9.1  [67.4-92.3]  75.8 ± 16.1  [52.6-97.1]
word-lr      62.6 ± 24.0  [33.0-80.0]  79.1 ± 15.6  [54.1-96.6]  74.0 ± 16.8  [58.2-98.9]
word-lr+cw   66.2 ± 16.7  [39.8-79.9]   77.6 ± 4.9  [70.8-84.4]  67.5 ± 12.2  [54.5-84.3]
word-svm     68.8 ± 16.3  [44.2-80.0]   83.8 ± 8.7  [74.2-96.6]  78.8 ± 13.9  [61.6-98.9]
word-svm+cw  68.0 ± 15.6  [44.3-80.0]   83.6 ± 8.7  [77.6-98.5]  77.3 ± 13.8  [58.2-94.7]
```

## BGL C, M7: line-level accuracy by subset (Table 5 style)

```
task              alert                                                         component                                              severity                                          
subset      known_class novel_class seen_msg seen_tmpl unseen_msg unseen_tmpl known_class seen_msg seen_tmpl unseen_msg unseen_tmpl known_class seen_msg seen_tmpl unseen_msg unseen_tmpl
model                                                                                                                                                                                    
char-lr           100.0         0.0    100.0      99.7       98.3        98.3        99.8    100.0     100.0       99.7        99.6        97.3    100.0     100.0       96.0        95.5
char-lr+cw         97.8         0.0     99.9      99.6       95.2        94.8        99.8    100.0     100.0       99.7        99.7        97.2     99.5      99.6       96.1        95.6
char-svm           97.9         0.0    100.0      99.7       95.3        95.0        99.8    100.0     100.0       99.7        99.7        97.3    100.0     100.0       96.1        95.6
char-svm+cw        97.8         0.0     99.9      99.6       95.2        94.8        99.8    100.0     100.0       99.7        99.7        59.1    100.0     100.0       40.2        32.8
word-lr           100.0         0.0    100.0      99.7       98.3        98.3        99.8    100.0     100.0       99.7        99.6        72.5    100.0     100.0       59.9        54.9
word-svm          100.0         0.0    100.0      99.7       98.3        98.3        99.8    100.0     100.0       99.7        99.7        74.6    100.0     100.0       63.0        58.4
```

## BGL C alert type: closed-set F1 cap and open-set novel-class AUROC

```
      model  f1_cap  novel_auroc
   word-svm   0.643        0.396
    word-lr   0.643        0.360
   char-svm   0.643        0.393
    char-lr   0.643        0.355
char-svm+cw   0.643        0.313
 char-lr+cw   0.643        0.299
```

## Tickets (English, 16,338), random splits R_s0-3, R_s42, M7: macro-F1 mean ± sd

```
task           priority       queue
model                              
char-lr      58.5 ± 0.5  56.8 ± 0.9
char-lr+cw   58.3 ± 0.8  54.5 ± 0.9
char-svm     58.8 ± 1.0  56.7 ± 1.3
char-svm+cw  58.5 ± 1.0  54.2 ± 0.8
word-lr      69.9 ± 0.5  68.3 ± 1.6
word-lr+cw   69.9 ± 1.0  69.6 ± 0.8
word-svm     70.4 ± 0.8  70.5 ± 1.2
word-svm+cw  70.4 ± 0.8  70.8 ± 1.3
```

## Sanity-check corpora, C, M7, line level

```
corpus        hdfs          hdfs_sessions openstack         
task     component severity       anomaly component severity
model                                                       
char-lr      100.0    100.0          99.8     100.0    100.0
char-svm     100.0    100.0          99.8     100.0    100.0
word-lr      100.0    100.0          99.9     100.0    100.0
word-svm     100.0    100.0          99.9     100.0    100.0
```

## BGL component, C: CPU latency ms/line (cloud container, 2 vCPU; report used an M1 Pro)

```
view             m7     raw
model                      
char-lr      0.0510  0.0549
char-lr+cw   0.0452     NaN
char-svm     0.0470  0.0583
char-svm+cw  0.0468     NaN
word-lr      0.0094  0.0101
word-svm     0.0088  0.0098
```
