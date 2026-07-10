import data
import train
import evaluate
import predict
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 10 13:37:59 2026

@author: breno
"""

array = data.load_data('../data/raw/points.csv')
print(type(array))
std_array, scaler = data.prepare_features(array)
model = train.train_model(std_array)
print(model)
print(evaluate.evaluate_model(model, std_array))
print(predict.predict(model, scaler, -23.55, -46.63))