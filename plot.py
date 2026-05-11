import csv
import matplotlib.pyplot as plt

N_values = []
times = []

try:
    with open('results.csv', 'r') as file:
        reader = csv.reader(file)
        next(reader) 
        for row in reader:
            N_values.append(int(row[0]))
            times.append(float(row[1]))
except FileNotFoundError:
    print("Error: results.csv not found.")
    exit()

plt.figure(figsize=(10, 6))
plt.plot(N_values, times, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)

plt.title('Distributed Matrix Multiplication: N vs Time', fontsize=14, fontweight='bold')
plt.xlabel('Matrix Size (N x N)', fontsize=12)
plt.ylabel('Time Taken (Seconds)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

for i in range(len(N_values)):
    plt.text(N_values[i], times[i] + (max(times)*0.02), f'{times[i]:.2f}s', ha='center', fontsize=9)

plt.tight_layout()
plt.show()