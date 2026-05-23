from main_copy import runtest
import numpy as np
import pandas as pd

window_start = np.array([0.2, -4.9, 0.2])
window_goal = np.array([
    [8.800, 12.300, 3.800],
    [7.687, 13.227, 4.449],
    [5.000, 13.610, 4.718],
    [2.313, 13.227, 4.449],
    [1.200, 12.300, 3.800],
    [2.313, 11.373, 3.151],
    [5.000, 10.990, 2.882],
    [7.687, 11.373, 3.151],
])

room_start = np.array([1.0, 5.0, 1.5])
room_goal = np.array([
    [1.7, 0.5, 1.7],
    [8.0, 1.0, 1.5],
    [6.0, 4.0, 3.0],
    [3.0, 3.6, 0.5],
    [3.0, 7.0, 1.0],
    [6.0, 8.0, 0.5],
    [8.0, 6.0, 1.5],
    [9.0, 7.5, 0.5],
])

envs = [
    ('E6 Window', './maps/E6_window.txt', window_start, window_goal,
     [3.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05],      # t1 values, decreasing from known working
     [1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.00125]),     # t2 values, decreasing from known working
    ('E7 Room',   './maps/E7_room.txt', room_start, room_goal,
     [0.3, 0.2, 0.1, 0.05, 0.025],     # t1 values
     [0.1, 0.05, 0.02, 0.01, 0.005]), # t2 values
]

results = []
for name, mapfile, start, goal, t1_values, t2_values in envs:
    for t1 in t1_values:
        for t2 in t2_values:
            for repeat in range(3):
                success, pathlength, path_success, times = runtest(
                    mapfile, start, goal,
                    verbose=False, dynamic_target=True,
                    goal1_stay=t1, goal_other_stay=t2
                )
                total_budget = t1 + 7 * t2
                results.append({
                    'env': name, 't1': t1, 't2': t2,
                    'total_budget': total_budget,
                    'repeat': repeat, 'success': success,
                    'goals_reached': int(np.sum(path_success)),
                    'max_planning_time': max(times),
                    'total_planning_time': sum(times),
                })
                print(f"{name}, t1={t1}, t2={t2}, budget={total_budget:.2f}s, success={success}, goals={int(np.sum(path_success))}/8, max_t={max(times):.3f}s")

df = pd.DataFrame(results)
df.to_csv('part3_time_sweep_results.csv', index=False)

summary = df.groupby(['env', 't1', 't2'])[['success', 'goals_reached', 'max_planning_time']].agg(['mean', 'std'])
print(summary)
