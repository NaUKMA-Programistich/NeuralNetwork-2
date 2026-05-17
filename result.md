➜ python3 main.py
Python: 3.14.0 on Darwin 25.0.0 (arm64)
Torch: 2.9.0
MPS built: True
MPS available: True
CUDA available: False
Selected device: mps
Num train samples: 5590
Batch images shape: torch.Size([32, 3, 224, 224])
Batch labels shape: torch.Size([32])
Device: mps
Start train: LeNet, device: mps, epochs: 10, learning rate: 0.001, log interval: 10
Epoch 1/10
Train Epoch: 1 [4160/4472 (93%)]Loss: 1.Loss: 1.364427
Validation Loss=1.4414, Acc=52.77%, Prec=0.5468, Rec=0.5277, F1=0.5260, ROC-AUC=0.8453, Top-3=0.8122
Epoch 2/10
Train Epoch: 2 [4160/4472 (93%)]Loss: 1.Loss: 1.193737
Validation Loss=1.2691, Acc=57.51%, Prec=0.6075, Rec=0.5751, F1=0.5790, ROC-AUC=0.8733, Top-3=0.8417
Epoch 3/10
Train Epoch: 3 [4160/4472 (93%)]Loss: 1.Loss: 0.938754
Validation Loss=1.2396, Acc=55.28%, Prec=0.6091, Rec=0.5528, F1=0.5565, ROC-AUC=0.8768, Top-3=0.8560
Epoch 4/10
Train Epoch: 4 [4160/4472 (93%)]Loss: 0.Loss: 0.585623
Validation Loss=1.3539, Acc=49.37%, Prec=0.5906, Rec=0.4937, F1=0.4743, ROC-AUC=0.8653, Top-3=0.8399
Epoch 5/10
Train Epoch: 5 [4160/4472 (93%)]Loss: 0.Loss: 0.775805
Validation Loss=1.6981, Acc=42.49%, Prec=0.6297, Rec=0.4249, F1=0.4177, ROC-AUC=0.8373, Top-3=0.7594
Epoch 6/10
Train Epoch: 6 [4160/4472 (93%)]Loss: 0.Loss: 0.526317
Validation Loss=1.3863, Acc=52.68%, Prec=0.5746, Rec=0.5268, F1=0.5217, ROC-AUC=0.8566, Top-3=0.8211
Epoch 7/10
Train Epoch: 7 [4160/4472 (93%)]Loss: 0.Loss: 0.249978
Validation Loss=1.4953, Acc=51.43%, Prec=0.5947, Rec=0.5143, F1=0.5217, ROC-AUC=0.8537, Top-3=0.8220
Epoch 8/10
Train Epoch: 8 [4160/4472 (93%)]Loss: 0.Loss: 0.069467
Validation Loss=1.8315, Acc=44.72%, Prec=0.5880, Rec=0.4472, F1=0.4576, ROC-AUC=0.8202, Top-3=0.7809
Epoch 9/10
Train Epoch: 9 [4160/4472 (93%)]Loss: 0.Loss: 0.042705
Validation Loss=1.4279, Acc=56.62%, Prec=0.5665, Rec=0.5662, F1=0.5626, ROC-AUC=0.8645, Top-3=0.8354
Epoch 10/10
Train Epoch: 10 [4160/4472 (93%)]oss: 0.Loss: 0.075526
Validation Loss=1.5997, Acc=54.47%, Prec=0.5988, Rec=0.5447, F1=0.5513, ROC-AUC=0.8491, Top-3=0.8256
Train done

LeNet Final: Acc=54.47%, Loss=1.5997, Prec=0.5988, Rec=0.5447, F1=0.5513, ROC-AUC=0.8491, Top-3=0.8256

Start train: AlexNet, device: mps, epochs: 10, learning rate: 0.001, log interval: 10
Epoch 1/10
Train Epoch: 1 [4160/4472 (93%)]Loss: 1.Loss: 1.803729
Validation Loss=1.3683, Acc=54.92%, Prec=0.6252, Rec=0.5492, F1=0.5426, ROC-AUC=0.8928, Top-3=0.8605
Epoch 2/10
Train Epoch: 2 [4160/4472 (93%)]Loss: 0.Loss: 1.066924
Validation Loss=1.0542, Acc=64.94%, Prec=0.7235, Rec=0.6494, F1=0.6475, ROC-AUC=0.9229, Top-3=0.9150
Epoch 3/10
Train Epoch: 3 [4160/4472 (93%)]Loss: 0.Loss: 0.704559
Validation Loss=0.7924, Acc=72.27%, Prec=0.7646, Rec=0.7227, F1=0.7161, ROC-AUC=0.9557, Top-3=0.9463
Epoch 4/10
Train Epoch: 4 [4160/4472 (93%)]Loss: 1.Loss: 0.647064
Validation Loss=0.7472, Acc=73.43%, Prec=0.7746, Rec=0.7343, F1=0.7299, ROC-AUC=0.9599, Top-3=0.9419
Epoch 5/10
Train Epoch: 5 [4160/4472 (93%)]Loss: 0.Loss: 0.322384
Validation Loss=0.7326, Acc=76.83%, Prec=0.7912, Rec=0.7683, F1=0.7604, ROC-AUC=0.9626, Top-3=0.9374
Epoch 6/10
Train Epoch: 6 [4160/4472 (93%)]Loss: 0.Loss: 0.351660
Validation Loss=0.6747, Acc=79.16%, Prec=0.8205, Rec=0.7916, F1=0.7926, ROC-AUC=0.9695, Top-3=0.9571
Epoch 7/10
Train Epoch: 7 [4160/4472 (93%)]Loss: 0.Loss: 0.237660
Validation Loss=1.1212, Acc=70.57%, Prec=0.8142, Rec=0.7057, F1=0.7125, ROC-AUC=0.9596, Top-3=0.9320
Epoch 8/10
Train Epoch: 8 [4160/4472 (93%)]Loss: 0.Loss: 0.500758
Validation Loss=0.5151, Acc=83.99%, Prec=0.8510, Rec=0.8399, F1=0.8404, ROC-AUC=0.9800, Top-3=0.9660
Epoch 9/10
Train Epoch: 9 [4160/4472 (93%)]Loss: 0.Loss: 0.302270
Validation Loss=0.5744, Acc=82.11%, Prec=0.8359, Rec=0.8211, F1=0.8230, ROC-AUC=0.9770, Top-3=0.9633
Epoch 10/10
Train Epoch: 10 [4160/4472 (93%)]oss: 0.Loss: 0.544354
Validation Loss=0.6522, Acc=82.29%, Prec=0.8371, Rec=0.8229, F1=0.8237, ROC-AUC=0.9765, Top-3=0.9633
Train done

AlexNet Final: Acc=82.29%, Loss=0.6522, Prec=0.8371, Rec=0.8229, F1=0.8237, ROC-AUC=0.9765, Top-3=0.9633

[I 2025-10-25 15:13:53,521] A new study created in memory with name: no-name-163aaa38-e97a-40f6-b749-764497f9b04b
[I 2025-10-25 15:15:48,063] Trial 0 finished with value: 56.61896243291592 and parameters: {'lr': 0.0001329291894316216, 'batch_size': 16, 'epochs': 5}. Best is trial 0 with value: 56.61896243291592.
[I 2025-10-25 15:19:03,353] Trial 1 finished with value: 56.082289803220036 and parameters: {'lr': 2.9375384576328295e-05, 'batch_size': 32, 'epochs': 9}. Best is trial 0 with value: 56.61896243291592.
[I 2025-10-25 15:21:55,094] Trial 2 finished with value: 59.12343470483005 and parameters: {'lr': 1.1527987128232396e-05, 'batch_size': 16, 'epochs': 6}. Best is trial 2 with value: 59.12343470483005.
[I 2025-10-25 15:23:46,736] Trial 3 pruned.                                                                                                                                          
[I 2025-10-25 15:24:41,912] Trial 4 pruned.                                                                                                                                          
[I 2025-10-25 15:25:36,511] Trial 5 pruned.                                                                                                                                          
[I 2025-10-25 15:27:27,131] Trial 6 pruned.                                                                                                                                          
[I 2025-10-25 15:29:17,082] Trial 7 pruned.                                                                                                                                          
[I 2025-10-25 15:30:11,700] Trial 8 pruned.                                                                                                                                          
[I 2025-10-25 15:31:33,395] Trial 9 pruned.                                                                                                                                          
[I 2025-10-25 15:33:27,995] Trial 10 pruned.                                                                                                                                         
[I 2025-10-25 15:35:24,058] Trial 11 finished with value: 57.15563506261181 and parameters: {'lr': 0.00011813822682686655, 'batch_size': 16, 'epochs': 5}. Best is trial 2 with value: 59.12343470483005.
[I 2025-10-25 15:36:21,468] Trial 12 pruned.                                                                                                                                         
[I 2025-10-25 15:39:13,013] Trial 13 finished with value: 69.85688729874776 and parameters: {'lr': 0.008241333361278637, 'batch_size': 16, 'epochs': 6}. Best is trial 13 with value: 69.85688729874776.
[I 2025-10-25 15:42:58,721] Trial 14 finished with value: 71.37745974955277 and parameters: {'lr': 0.007217829607575594, 'batch_size': 16, 'epochs': 8}. Best is trial 14 with value: 71.37745974955277.
[I 2025-10-25 15:46:45,899] Trial 15 finished with value: 68.87298747763865 and parameters: {'lr': 0.007888880434876304, 'batch_size': 16, 'epochs': 8}. Best is trial 14 with value: 71.37745974955277.
[I 2025-10-25 15:50:01,658] Trial 16 pruned.                                                                                                                                         
[I 2025-10-25 15:50:57,858] Trial 17 pruned.                                                                                                                                         
[I 2025-10-25 15:51:52,264] Trial 18 pruned.                                                                                                                                         
[I 2025-10-25 15:52:48,480] Trial 19 pruned.                                                                                                                                         
Best trial: 14. Best value: 71.3775: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████| 20/20 [38:54<00:00, 116.75s/it]
LeNet Optimization Results: Best accuracy: 71.38%
[I 2025-10-25 15:52:48,482] A new study created in memory with name: no-name-d3824ce9-e95f-4a7e-97a6-2526c3b938af
[I 2025-10-25 15:55:22,856] Trial 0 finished with value: 83.36314847942755 and parameters: {'lr': 0.0001329291894316216, 'batch_size': 16, 'dropout': 0.3624074561769746, 'epochs': 5, 'weight_decay': 1.493656855461763e-06}. Best is trial 0 with value: 83.36314847942755.
[I 2025-10-25 15:59:44,972] Trial 1 finished with value: 74.95527728085868 and parameters: {'lr': 0.003967605077052989, 'batch_size': 32, 'dropout': 0.6879639408647977, 'epochs': 9, 'weight_decay': 4.335281794951567e-06}. Best is trial 0 with value: 83.36314847942755.
[I 2025-10-25 16:02:34,862] Trial 2 finished with value: 86.31484794275492 and parameters: {'lr': 3.511356313970405e-05, 'batch_size': 64, 'dropout': 0.4727780074568463, 'epochs': 6, 'weight_decay': 6.847920095574779e-05}. Best is trial 2 with value: 86.31484794275492.
[I 2025-10-25 16:03:29,246] Trial 3 pruned.                                                                                                                                          
[I 2025-10-25 16:04:27,441] Trial 4 pruned.                                                                                                                                          
[I 2025-10-25 16:05:24,382] Trial 5 pruned.                                                                                                                                          
[I 2025-10-25 16:09:29,881] Trial 6 finished with value: 86.31484794275492 and parameters: {'lr': 1.2681352169084594e-05, 'batch_size': 16, 'dropout': 0.42468443043576437, 'epochs': 8, 'weight_decay': 4.366473592979636e-05}. Best is trial 2 with value: 86.31484794275492.
[I 2025-10-25 16:10:30,701] Trial 7 pruned.                                                                                                                                          
[I 2025-10-25 16:11:26,018] Trial 8 pruned.                                                                                                                                          
[I 2025-10-25 16:12:24,680] Trial 9 pruned.                                                                                                                                          
[I 2025-10-25 16:13:20,356] Trial 10 pruned.                                                                                                                                         
[I 2025-10-25 16:17:23,445] Trial 11 finished with value: 86.94096601073345 and parameters: {'lr': 1.3066991237906973e-05, 'batch_size': 16, 'dropout': 0.41216271841324914, 'epochs': 8, 'weight_decay': 4.520071476614974e-05}. Best is trial 11 with value: 86.94096601073345.
[I 2025-10-25 16:20:55,432] Trial 12 pruned.                                                                                                                                         
[I 2025-10-25 16:21:54,551] Trial 13 pruned.                                                                                                                                         
[I 2025-10-25 16:23:18,308] Trial 14 pruned.                                                                                                                                         
[I 2025-10-25 16:24:13,825] Trial 15 pruned.                                                                                                                                         
[I 2025-10-25 16:25:15,157] Trial 16 pruned.                                                                                                                                         
[I 2025-10-25 16:27:44,261] Trial 17 pruned.                                                                                                                                         
[I 2025-10-25 16:28:38,674] Trial 18 pruned.                                                                                                                                         
[I 2025-10-25 16:31:25,485] Trial 19 finished with value: 86.94096601073345 and parameters: {'lr': 2.2513479574604037e-05, 'batch_size': 32, 'dropout': 0.3600173599036435, 'epochs': 6, 'weight_decay': 1.8696978232095017e-05}. Best is trial 11 with value: 86.94096601073345.
Best trial: 11. Best value: 86.941: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 20/20 [38:37<00:00, 115.85s/it]
AlexNet Optimization Results: Best accuracy: 86.94%
Generating LeNet optimization visualizations
Generating AlexNet optimization visualizations
Training optimized LeNet
Start train: LeNet_Optimized, device: mps, epochs: 8, learning rate: 0.007217829607575594, log interval: 10
Epoch 1/8
Train Epoch: 1 [4320/4472 (96%)]Loss: 1.Loss: 1.179978
Validation Loss=1.4181, Acc=45.80%, Prec=0.4708, Rec=0.4580, F1=0.4396, ROC-AUC=0.8362, Top-3=0.7952
Epoch 2/8
Train Epoch: 2 [4320/4472 (96%)]Loss: 1.Loss: 1.211674
Validation Loss=1.1549, Acc=56.35%, Prec=0.5961, Rec=0.5635, F1=0.5607, ROC-AUC=0.8930, Top-3=0.8667
Epoch 3/8
Train Epoch: 3 [4320/4472 (96%)]Loss: 0.Loss: 1.462127
Validation Loss=1.2330, Acc=57.51%, Prec=0.6674, Rec=0.5751, F1=0.5525, ROC-AUC=0.9073, Top-3=0.8426
Epoch 4/8
Train Epoch: 4 [4320/4472 (96%)]Loss: 0.Loss: 0.696812
Validation Loss=1.0314, Acc=64.40%, Prec=0.7111, Rec=0.6440, F1=0.6527, ROC-AUC=0.9266, Top-3=0.9043
Epoch 5/8
Train Epoch: 5 [4320/4472 (96%)]Loss: 0.Loss: 0.529262
Validation Loss=0.9580, Acc=68.69%, Prec=0.7075, Rec=0.6869, F1=0.6887, ROC-AUC=0.9311, Top-3=0.9150
Epoch 6/8
Train Epoch: 6 [4320/4472 (96%)]Loss: 0.Loss: 0.101302
Validation Loss=1.6478, Acc=55.10%, Prec=0.7239, Rec=0.5510, F1=0.5590, ROC-AUC=0.9090, Top-3=0.8971
Epoch 7/8
Train Epoch: 7 [4320/4472 (96%)]Loss: 0.Loss: 0.355999
Validation Loss=1.5956, Acc=60.64%, Prec=0.6817, Rec=0.6064, F1=0.6008, ROC-AUC=0.9144, Top-3=0.8640
Epoch 8/8
Train Epoch: 8 [4320/4472 (96%)]Loss: 0.Loss: 0.609737
Validation Loss=2.4057, Acc=52.42%, Prec=0.7064, Rec=0.5242, F1=0.5238, ROC-AUC=0.8972, Top-3=0.8274
Train done

LeNet_Optimized Final: Acc=52.42%, Loss=2.4057, Prec=0.7064, Rec=0.5242, F1=0.5238, ROC-AUC=0.8972, Top-3=0.8274

Training optimized AlexNet
Start train: AlexNet_Optimized, device: mps, epochs: 8, learning rate: 1.3066991237906973e-05, log interval: 10
Epoch 1/8
Train Epoch: 1 [4320/4472 (96%)]Loss: 1.Loss: 1.054137
Validation Loss=0.7753, Acc=74.51%, Prec=0.7584, Rec=0.7451, F1=0.7460, ROC-AUC=0.9519, Top-3=0.9454
Epoch 2/8
Train Epoch: 2 [4320/4472 (96%)]Loss: 0.Loss: 0.402231
Validation Loss=0.5871, Acc=81.57%, Prec=0.8173, Rec=0.8157, F1=0.8155, ROC-AUC=0.9687, Top-3=0.9660
Epoch 3/8
Train Epoch: 3 [4320/4472 (96%)]Loss: 0.Loss: 0.708933
Validation Loss=0.5199, Acc=82.65%, Prec=0.8281, Rec=0.8265, F1=0.8257, ROC-AUC=0.9758, Top-3=0.9669
Epoch 4/8
Train Epoch: 4 [4320/4472 (96%)]Loss: 0.Loss: 0.405280
Validation Loss=0.4901, Acc=83.36%, Prec=0.8391, Rec=0.8336, F1=0.8342, ROC-AUC=0.9775, Top-3=0.9696
Epoch 5/8
Train Epoch: 5 [4320/4472 (96%)]Loss: 0.Loss: 0.132703
Validation Loss=0.4531, Acc=85.06%, Prec=0.8581, Rec=0.8506, F1=0.8507, ROC-AUC=0.9810, Top-3=0.9723
Epoch 6/8
Train Epoch: 6 [4320/4472 (96%)]Loss: 0.Loss: 0.122546
Validation Loss=0.4816, Acc=83.90%, Prec=0.8408, Rec=0.8390, F1=0.8375, ROC-AUC=0.9786, Top-3=0.9705
Epoch 7/8
Train Epoch: 7 [4320/4472 (96%)]Loss: 0.Loss: 0.208113
Validation Loss=0.4284, Acc=86.76%, Prec=0.8715, Rec=0.8676, F1=0.8677, ROC-AUC=0.9825, Top-3=0.9705
Epoch 8/8
Train Epoch: 8 [4320/4472 (96%)]Loss: 0.Loss: 0.115034
Validation Loss=0.4783, Acc=86.31%, Prec=0.8679, Rec=0.8631, F1=0.8611, ROC-AUC=0.9818, Top-3=0.9642
Train done

AlexNet_Optimized Final: Acc=86.31%, Loss=0.4783, Prec=0.8679, Rec=0.8631, F1=0.8611, ROC-AUC=0.9818, Top-3=0.9642