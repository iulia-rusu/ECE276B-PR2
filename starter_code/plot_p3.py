import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

df = pd.read_csv('part3_time_sweep_results.csv')

# mean over repeats
summary = df.groupby(['env', 't1', 't2']).agg(
    success_rate=('success', 'mean'),
    mean_goals=('goals_reached', 'mean'),
    max_plan_t=('max_planning_time', 'max')
).reset_index()
summary['total_budget'] = summary['t1'] + 7 * summary['t2']

envs = ['E6 Window', 'E7 Room']
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, env in zip(axes, envs):
    sub = summary[summary['env'] == env]
    pivot = sub.pivot(index='t1', columns='t2', values='success_rate')
    pivot = pivot.sort_index(ascending=False)

    im = ax.imshow(pivot.values, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f'{v}' for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f'{v}' for v in pivot.index])
    ax.set_xlabel('t2 (s)')
    ax.set_ylabel('t1 (s)')
    ax.set_title(f'{env} — Success Rate\n(green=100%, red=0%)')

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            budget = pivot.index[i] + 7 * pivot.columns[j]
            ax.text(j, i, f'{val:.0%}\n{budget:.2f}s', ha='center', va='center', fontsize=7)

    plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig('p3_success_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Plot 2: goals reached vs total budget ---
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
for ax, env in zip(axes2, envs):
    sub = summary[summary['env'] == env].sort_values('total_budget')
    ax.scatter(sub['total_budget'], sub['mean_goals'], c=sub['success_rate'],
               cmap='RdYlGn', vmin=0, vmax=1, s=80, edgecolors='k', linewidths=0.5)
    ax.axhline(8, color='gray', linestyle='--', linewidth=0.8, label='all 8 goals')
    ax.set_xlabel('t1 + 7·t2 (s)')
    ax.set_ylabel('Mean goals reached (out of 8)')
    ax.set_title(env)
    ax.set_ylim(0, 8.5)
    ax.legend()

plt.tight_layout()
plt.savefig('p3_goals_vs_budget.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Print minimum budget with 100% success ---
print("\nMinimum t1+7t2 with 100% success rate:")
for env in envs:
    sub = summary[(summary['env'] == env) & (summary['success_rate'] == 1.0)]
    if not sub.empty:
        min_row = sub.loc[sub['total_budget'].idxmin()]
        print(f"  {env}: t1={min_row['t1']}, t2={min_row['t2']}, total={min_row['total_budget']:.3f}s")
    else:
        print(f"  {env}: no combination achieved 100% success")
