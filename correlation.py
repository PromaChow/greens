import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("/metrics.csv")

impact_cols = ["Total Energy [Joules]", "CO2 from energy", "avg. Power [Watts]", "avg. CPU utilization [%]"]
non_test_metrics = [
    'raw_metrics.json_non_test_comments', 'raw_metrics.json_non_test_single_comments', 'raw_metrics.json_non_test_multi', 
    'raw_metrics.json_non_test_blank', 'halstead.json_non_test_N1', 'halstead.json_non_test_N2', 'halstead.json_non_test_vocabulary', 
    'halstead.json_non_test_length', 'raw_metrics.json_non_test_loc', 'raw_metrics.json_non_test_sloc', 'raw_metrics.json_non_test_lloc', 
    'complexity.json_non_test_total_classes', 'complexity.json_non_test_total_methods', 'halstead.json_non_test_bugs', 
    'halstead.json_non_test_effort', 'halstead.json_non_test_difficulty', 'complexity.json_non_test_average_method_complexity', 
    'complexity.json_non_test_max_method_complexity'
]
test_metrics = [
    'raw_metrics.json_test_comments', 'raw_metrics.json_test_single_comments', 'raw_metrics.json_test_multi', 
    'raw_metrics.json_test_blank', 'halstead.json_test_N1', 'halstead.json_test_N2', 'halstead.json_test_vocabulary', 
    'halstead.json_test_length', 'raw_metrics.json_test_loc', 'raw_metrics.json_test_sloc', 'raw_metrics.json_test_lloc', 
    'complexity.json_test_total_classes', 'complexity.json_test_total_methods', 'halstead.json_test_bugs', 
    'halstead.json_test_effort', 'halstead.json_test_difficulty', 'complexity.json_test_average_method_complexity', 
    'complexity.json_test_max_method_complexity'
]

def clean_label(label):
    label_map = {
        'raw_metrics.json_non_test_comments': 'Comments',
        'raw_metrics.json_non_test_single_comments': 'Single Comments',
        'raw_metrics.json_non_test_multi': 'Multi-line Comments',
        'raw_metrics.json_non_test_blank': 'Blank Lines',
        'halstead.json_non_test_N1': 'Operators (N1)',
        'halstead.json_non_test_N2': 'Operands (N2)',
        'halstead.json_non_test_vocabulary': 'Halstead Vocabulary',
        'halstead.json_non_test_length': 'Program Length',
        'raw_metrics.json_non_test_loc': 'LOC',
        'raw_metrics.json_non_test_sloc': 'SLOC',
        'raw_metrics.json_non_test_lloc': 'LLOC',
        'complexity.json_non_test_total_classes': 'Total Classes',
        'complexity.json_non_test_total_methods': 'Total Methods',
        'halstead.json_non_test_bugs': 'Halstead Est. Bugs',
        'halstead.json_non_test_effort': 'Halstead Effort',
        'halstead.json_non_test_difficulty': 'Halstead Difficulty',
        'complexity.json_non_test_average_method_complexity': 'Avg Method Complexity',
        'complexity.json_non_test_max_method_complexity': 'Max Method Complexity',
        'Total Energy [Joules]': 'Energy (J)',
        'CO2 from energy': 'CO₂ (g)',
        'avg. Power [Watts]': 'Power (W)',
        'avg. CPU utilization [%]': 'CPU Utilisation(%)',
        'raw_metrics.json_test_comments': 'Comments',
        'raw_metrics.json_test_single_comments': 'Single Comments',
        'raw_metrics.json_test_multi': 'Multi-line Comments',
        'raw_metrics.json_test_blank': 'Blank Lines',
        'halstead.json_test_N1': 'Operators (N1)',
        'halstead.json_test_N2': 'Operands (N2)',
        'halstead.json_test_vocabulary': 'Halstead Vocabulary',
        'halstead.json_test_length': 'Program Length',
        'raw_metrics.json_test_loc': 'LOC',
        'raw_metrics.json_test_sloc': 'SLOC',
        'raw_metrics.json_test_lloc': 'LLOC',
        'complexity.json_test_total_classes': 'Total Classes',
        'complexity.json_test_total_methods': 'Total Methods',
        'halstead.json_test_bugs': 'Halstead Est. Bugs',
        'halstead.json_test_effort': 'Halstead Effort',
        'halstead.json_test_difficulty': 'Halstead Difficulty',
        'complexity.json_test_average_method_complexity': 'Avg Method Complexity',
        'complexity.json_test_max_method_complexity': 'Max Method Complexity'
    }
    return label_map.get(label, label)

available_test = [col for col in test_metrics if col in df.columns]
available_non_test = [col for col in non_test_metrics if col in df.columns]
available_impact = [col for col in impact_cols if col in df.columns]

def filter_meaningful_correlations(corr_matrix, threshold=0.05):
    max_abs_corr = corr_matrix.abs().max(axis=1)
    meaningful_rows = max_abs_corr[max_abs_corr > threshold].index
    return corr_matrix.loc[meaningful_rows]

corr_test = df[available_test + available_impact].corr()[available_impact].loc[available_test]
corr_non_test = df[available_non_test + available_impact].corr()[available_impact].loc[available_non_test]

corr_test_filtered = filter_meaningful_correlations(corr_test, threshold=0.05)
corr_non_test_filtered = filter_meaningful_correlations(corr_non_test, threshold=0.05)

metric_base_names = {}
for col in available_test:
    base_name = clean_label(col)
    metric_base_names[col] = base_name

for col in available_non_test:
    base_name = clean_label(col)
    metric_base_names[col] = base_name

corr_test_filtered.index = [clean_label(idx) for idx in corr_test_filtered.index]
corr_test_filtered.columns = [clean_label(col) for col in corr_test_filtered.columns]

corr_non_test_filtered.index = [clean_label(idx) for idx in corr_non_test_filtered.index]
corr_non_test_filtered.columns = [clean_label(col) for col in corr_non_test_filtered.columns]

def create_grouped_bar_chart(corr_test, corr_non_test, filename, impact_metric='Total Energy [Joules]'):
    common_metrics = sorted(list(set(corr_test.index) & set(corr_non_test.index)))

    if len(common_metrics) == 0:
        return

    impact_clean = clean_label(impact_metric)

    if impact_clean not in corr_test.columns or impact_clean not in corr_non_test.columns:
        return

    test_vals = corr_test.loc[common_metrics, impact_clean]
    non_test_vals = corr_non_test.loc[common_metrics, impact_clean]

    plot_df = pd.DataFrame({
        'Metric': common_metrics,
        'Test Code': test_vals.values,
        'Non-Test Code': non_test_vals.values
    })

    plot_df['abs_diff'] = abs(plot_df['Test Code'] - plot_df['Non-Test Code'])
    plot_df = plot_df.sort_values('abs_diff', ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    x = np.arange(len(plot_df))
    width = 0.35

    bars1 = ax.bar(x - width/2, plot_df['Test Code'], width, label='Test Code',
                   color='#97ba73', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, plot_df['Non-Test Code'], width, label='Source Code',
                   color='#336891', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Code Quality Metrics', fontweight='bold')
    ax.set_ylabel(f'Correlation with {impact_clean}', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df['Metric'], rotation=45, ha='right')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.legend(frameon=True, loc='best')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    plt.savefig(filename, dpi=300, bbox_inches='tight', format='png', facecolor='white')
    plt.savefig(filename.replace('.png', '.pdf'), dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(filename.replace('.png', '.svg'), bbox_inches='tight', format='svg')
    plt.show()
    plt.close()

for impact_metric in available_impact:
    impact_clean = clean_label(impact_metric)
    safe_name = impact_clean.replace(' ', '_').replace('(', '').replace(')', '').replace('₂', '2')
    create_grouped_bar_chart(corr_test_filtered, corr_non_test_filtered,
                             f'fig_bar_test_vs_nontest_{safe_name}.png',
                             impact_metric=impact_metric)
