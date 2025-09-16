# EE641 Homework 01
- Name: Yu-Hung Kung
- Email: yuhungku@usc.edu
- USCID: 3431428440

# Dataset initialization
- execute the **generate_datasets.py** with parameter
```
python generate_datasets.py --seed 641 --num_train 1000 --num_val 200
```

## Problem 1
- how to run the program:
```
# training
python train.py

# evaluate
python evaluate.py
```

## Problem 2
- how to run the program:
```
# training
python train.py

# evaluate
python evaluate.py

# experiment with different parameters and analyze the outcome
python baseline.py
```

### Network Architectures
- initialize model with three parameters:
    - **num_keypoints**: number of key points in the training dataset
    - **output_size**: output size of image (default 64)
    - **use_skip_connections**: whether decoder use the encoder's output or not (default True) 
