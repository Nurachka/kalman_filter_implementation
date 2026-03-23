import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
from kalman_filter import Kalman_filter

num_samples = 100
dt = 0.5  # time step, matching your A_matrix
v = np.linspace(0, 2, num_samples)
x = np.zeros(num_samples)
for i in range(1, num_samples):
    x[i] = x[i-1] + v[i-1] * dt


A_matrix = np.array([[1, 0.5], [0, 1]])  

states = np.matmul(A_matrix, np.array([x, v])) + np.random.normal(0, 0.004, (2, num_samples))

H_matrix = np.array([[0.0, 1.0]])

observation = np.matmul(H_matrix, np.array([x, v])) + np.random.normal(0,0.1, (1, num_samples))

X0 = np.zeros(2)
P0 = 1*np.eye(2)
R = 0.001
Q = 0.0025*np.eye(2)

kalman_filter = Kalman_filter(X0, P0, R, Q)

for index in range(num_samples):
    predicted_states, P_matrix_predicted = kalman_filter.prediction_step(A_matrix)
    corrected_states = kalman_filter.correction_step(observation[:, index], H_matrix, predicted_states, P_matrix_predicted)

corrected_states = np.array(kalman_filter.corrected_states)


plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(states[0], label='State Position', marker='o')
plt.plot(corrected_states[:,0], label='Kalman Filtered Position', marker='o')
plt.title('Position Estimation'),
plt.xlabel('Sample Index')
plt.ylabel('Position')
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(states[1], label='State Velocity', marker='o')
plt.plot(observation[0], label='Observation Velocity', marker='o')
plt.plot(corrected_states[:, 1], label='Kalman Filtered Velocity', marker='o')
plt.title('Velocity Estimation')
plt.xlabel('Sample Index')
plt.ylabel('Velocity')
plt.legend()
plt.tight_layout()
plt.show()