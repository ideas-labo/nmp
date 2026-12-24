import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Defaults used only when this file is executed as a script.
root_dir = None
max_workers = 14

def clean_workload(name):
    return name.replace('.csv', '')
    
def init_worker(b_lookup, c_lookup, perf_lookup):
    """
    Initialize each worker once.
    Keep lookup dictionaries in worker globals
    to avoid sending them with every task.
    """
    global shared_b_lookup, shared_c_lookup, shared_perf_lookup
    shared_b_lookup = b_lookup
    shared_c_lookup = c_lookup
    shared_perf_lookup = perf_lookup

def build_lookup_table(df):
    """
    Convert the data frame to a lookup dictionary.
    Sort workload pairs to make keys independent of direction.
    Value: List of tuples (Config1, Config2, TotalPerf)
    """
    lookup = {}
    perflookup = {}
    
    df['Workload1'] = df['Workload1'].apply(clean_workload)
    df['Workload2'] = df['Workload2'].apply(clean_workload)
    
    df['Feature_Clean'] = df['Different Feature'].str.replace('_with_labels', '')
    
    df = df[df['Config1'] != df['Config2']]
    
    df['Total_Perf'] = (df['Perf1_Workload1'] + df['Perf2_Workload1'] + 
                        df['Perf1_Workload2'] + df['Perf2_Workload2'])
    
    for row in df.itertuples(index=False):
        w1 = row.Workload1
        w2 = row.Workload2
        feat = row.Feature_Clean
        c1 = row.Config1
        c2 = row.Config2
        perf = row.Total_Perf
        pf1w1 = row.Perf1_Workload1
        pf1w2 = row.Perf1_Workload2
        pf2w1 = row.Perf2_Workload1
        pf2w2 = row.Perf2_Workload2
        
        if w1 < w2:
            key = (w1, w2, feat)
        else:
            key = (w2, w1, feat)
        
        if key not in lookup:
            lookup[key] = []

        lookup[key].append((c1, c2, perf))

        key = (c1, w1, feat)
        
        if key not in perflookup:
            perflookup[key] = []
            perflookup[key].append(pf1w1)
        
        key = (c1, w2, feat)
        
        if key not in perflookup:
            perflookup[key] = []
            perflookup[key].append(pf1w2)
        
        key = (c2, w1, feat)
        
        if key not in perflookup:
            perflookup[key] = []
            perflookup[key].append(pf2w1)
        
        key = (c2, w2, feat)
        
        if key not in perflookup:
            perflookup[key] = []
            perflookup[key].append(pf2w2)
        
        
    return lookup, perflookup



def process_single_ranking(args):
    """Process a single ranking column in one worker."""
    (exp_name, exp_path, option_folder, ranking_col, 
     ranks_df, b_lookup, c_lookup, output_root, csv_output_root, pef_lookup) = args
    
    try:
        option_name_clean = option_folder.replace('_with_labels', '')
        
        workloads = ranks_df[ranking_col].dropna().tolist()
        n = len(workloads)
        is_random = ranking_col.startswith('RandomSelection')
        workload_perf = {w: 0 for w in workloads}

        for idx, workload in enumerate(workloads):
            total_perf = 0
            used_test = set()

            for jdx in range(idx+1, n):
            # for jdx in range(n - 1, idx, -1):
                partner = workloads[jdx]
                
                if workload < partner:
                    key = (workload, partner, option_name_clean)
                else:
                    key = (partner, workload, option_name_clean)

                matched_rows_c = c_lookup.get(key)
                
                if matched_rows_c:
                    for c1, c2, perf in matched_rows_c:
                        # if c1 < c2:
                        #     config_pair = (c1, c2)
                        # else:
                        #     config_pair = (c2, c1)
                        
                        key = (c1, workloads[idx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c1, workloads[jdx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c2, workloads[idx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c2, workloads[jdx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        break
                    break

                matched_rows_b = b_lookup.get(key)
                
                if matched_rows_b:
                    for c1, c2, perf in matched_rows_b:
                        key = (c1, workloads[idx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c1, workloads[jdx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c2, workloads[idx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)

                        key = (c2, workloads[jdx], option_name_clean)
                        if key not in used_test:
                            total_perf += abs(pef_lookup.get(key)[0])
                        used_test.add(key)


            workload_perf[workload] = total_perf

        save_df = pd.DataFrame({
            'Workload': list(workload_perf.keys()),
            'AccumulatedPerformance': list(workload_perf.values())
        })
        save_dir = os.path.join(csv_output_root, option_folder)
        os.makedirs(save_dir, exist_ok=True)
        save_df.to_csv(os.path.join(save_dir, f'{ranking_col}.csv'), index=False)

        if not is_random:
            x_ranks = list(range(1, len(workloads) + 1))
            y_values = [workload_perf[w] for w in workloads]
            
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(x_ranks, y_values, marker='o', label=ranking_col)
            ax.set_xlabel('Rank')
            ax.set_ylabel('Accumulated Performance (Sum of 4 Metrics)')
            ax.set_title(f'{option_folder} - {ranking_col}')
            ax.legend()
            ax.grid(True)

            output_dir = os.path.join(output_root, option_folder)
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(os.path.join(output_dir, f'{ranking_col}.png'), dpi=100)
            plt.close(fig)

        return (True, exp_name, option_folder, ranking_col, is_random, workload_perf, workloads)
    
    except Exception as e:
        return (False, exp_name, option_folder, ranking_col, str(e))


def process_experiment(exp_name):
    """Prepare data and tasks for one experiment."""
    try:
        exp_path = os.path.join(root_dir, exp_name)
        if not os.path.isdir(exp_path):
            return []

        print(f"Preparing {exp_name}")

        rankings_folder = os.path.join(exp_path, 'filename_rankings')
        if not os.path.exists(rankings_folder):
            print(f"Missing directory: {rankings_folder}")
            return []

        file_b, file_c = None, None
        for file in os.listdir(exp_path):
            if file.endswith('negative_comparisons.csv'):
                file_b = os.path.join(exp_path, file)
            elif file.endswith('conflicting_comparisons1.csv'):
                file_c = os.path.join(exp_path, file)

        if file_b is None or file_c is None:
            print(f"Skipping {exp_name} because required files are missing")
            return []

        print(f"Building lookup tables")
        b_df_raw = pd.read_csv(file_b)
        c_df_raw = pd.read_csv(file_c)
        
        b_lookup, perf_lookup1 = build_lookup_table(b_df_raw)
        c_lookup, perf_lookup2 = build_lookup_table(c_df_raw)

        perf_lookup1.update(perf_lookup2)
        
        del b_df_raw
        del c_df_raw
        del perf_lookup2

        output_root = os.path.join(exp_path, 'plots')
        csv_output_root = os.path.join(exp_path, 'workload_csv')
        os.makedirs(output_root, exist_ok=True)
        os.makedirs(csv_output_root, exist_ok=True)

        tasks = []
        for option_folder in os.listdir(rankings_folder):
            option_path = os.path.join(rankings_folder, option_folder)
            if not os.path.isdir(option_path):
                continue

            ranks_file = os.path.join(option_path, 'filename_rankings.csv')
            if not os.path.exists(ranks_file):
                continue

            ranks_df = pd.read_csv(ranks_file)
            
            for ranking_col in ranks_df.columns:
                ranks_df[ranking_col] = ranks_df[ranking_col].astype(str).apply(clean_workload)
                
                tasks.append((exp_name, exp_path, option_folder, ranking_col,
                            ranks_df, b_lookup, c_lookup, output_root, csv_output_root, perf_lookup1))

        print(f"Prepared {len(tasks)} tasks for {exp_name}")
        return tasks

    except Exception as e:
        print(f"Could not prepare {exp_name}: {e}")
        import traceback
        traceback.print_exc()
        return []


def aggregate_random_plots(exp_path, option_folder, random_results):
    """Aggregate random selection results."""
    try:
        if not random_results:
            return
        
        random_workload_perf_list = []
        for result in random_results:
            workload_perf, workloads = result
            y_values = [workload_perf[w] for w in workloads]
            random_workload_perf_list.append(y_values)
        
        random_workload_perf_array = np.array(random_workload_perf_list)
        mean_perf = np.mean(random_workload_perf_array, axis=0)
        std_perf = np.std(random_workload_perf_array, axis=0)
        x_ranks = list(range(1, random_workload_perf_array.shape[1] + 1))

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(x_ranks, mean_perf, label='RandomSelection Mean', color='green')
        ax.fill_between(x_ranks, mean_perf - std_perf, mean_perf + std_perf,
                       color='green', alpha=0.2, label='±1 Std Dev')
        ax.set_xlabel('Rank')
        ax.set_ylabel('Accumulated Performance (Sum of 4 Metrics)')
        ax.set_title(f'{option_folder} - RandomSelection (Aggregated)')
        ax.legend()
        ax.grid(True)

        output_dir = os.path.join(exp_path, 'plots', option_folder)
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'RandomSelection_Aggregated.png'), dpi=100)
        plt.close(fig)
        
        print(f"Created random selection plot for {option_folder}")
    except Exception as e:
        print(f"Plot generation failed: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", required=True)
    root_dir = parser.parse_args().root_dir
    if not os.path.exists(root_dir):
        print(f"Missing root directory: {root_dir}")
        exit(1)

    exp_names = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    if not exp_names:
        print(f"No experiment directories found")
        exit(1)

    print(f"Found {len(exp_names)} experiment directories")
    
    all_tasks = []
    exp_task_map = {}
    
    for exp_name in exp_names:
        tasks = process_experiment(exp_name)
        all_tasks.extend(tasks)
        exp_task_map[exp_name] = len(tasks)

    print(f"Using {max_workers} workers for {len(all_tasks)} tasks")

    results_by_exp_option = {}
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_ranking, task) for task in all_tasks]
        
        with tqdm(total=len(all_tasks), desc="Overall progress") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result[0]:
                        _, exp_name, option_folder, ranking_col, is_random, workload_perf, workloads = result
                        pbar.set_description(f"Completed {exp_name}/{option_folder}/{ranking_col}")
                        
                        if is_random:
                            key = (exp_name, option_folder)
                            if key not in results_by_exp_option:
                                results_by_exp_option[key] = []
                            results_by_exp_option[key].append((workload_perf, workloads))
                    else:
                        _, exp_name, option_folder, ranking_col, error = result
                        print(f"Failed {exp_name}/{option_folder}/{ranking_col}: {error}")
                except Exception as e:
                    print(f"Task error: {e}")
                finally:
                    pbar.update(1)

    print("Generating random selection plots")
    for (exp_name, option_folder), random_results in results_by_exp_option.items():
        exp_path = os.path.join(root_dir, exp_name)
        aggregate_random_plots(exp_path, option_folder, random_results)

    print("Processing complete")
    print(f"Tasks by experiment")
    for exp_name, count in exp_task_map.items():
        print(f"  {exp_name}: {count} tasks")
