from main2 import runtest
import numpy as np
import pandas as pd

envs = [
    ('E1 Flappy Bird', './maps/E1_flappy_bird.txt', np.array([0.5, 2.5, 5.5]), np.array([19.0, 2.5, 5.5])),
    ('E2 Maze',        './maps/E2_maze.txt',         np.array([0.0, 0.0, 1.0]), np.array([12.0, 12.0, 5.0])),
    ('E3 Monza',       './maps/E3_monza.txt',        np.array([0.5, 1.0, 4.9]), np.array([3.8, 1.0, 0.1])),
    ('E4 Single Cube', './maps/E4_single_cube.txt',  np.array([2.3, 2.3, 1.3]), np.array([7.0, 7.0, 5.5])),
    ('E5 Tower',       './maps/E5_tower.txt',        np.array([2.5, 4.0, 0.5]), np.array([4.0, 2.5, 19.5])),
]

results = []
for epsilon in [0.3, 0.5, 1.0]:
    for goal_samplep in [0.8, 0.9, 0.99]:
        for name, mapfile, start, goal in envs:
            for repeat in range(3):
                success, pathlength, nodes, elapsed = runtest(mapfile, start, goal,
                                            verbose=False, epsilon=epsilon,
                                            goal_samplep=goal_samplep, n=300000)
                results.append({
                    'env': name, 'epsilon': epsilon, 'goal_samplep': goal_samplep,
                    'repeat': repeat, 'success': success, 'pathlength': pathlength,
                    'nodes': nodes, 'elapsed': elapsed
                })
                print(f"{name}, eps={epsilon}, samplep={goal_samplep}, success={success}, len={pathlength:.2f}, nodes={nodes}, t={elapsed:.3f}s")

df = pd.DataFrame(results)
df.to_csv('sweep_results.csv', index=False)

# mean/std by epsilon and env
summary = df.groupby(['env', 'epsilon'])[['success', 'pathlength', 'nodes', 'elapsed']].agg(['mean', 'std'])
print(summary)