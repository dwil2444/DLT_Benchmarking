from evaluations.benchmark_syntactic_metrics import plot_positive_deltas, plot_correlations
import pandas as pd
import fire

def plot(input_csv:str, delta_output_path:str, correlation_output_path:str, dataset_name:str):

    df_old = pd.read_csv(input_csv)
    df = df_old.rename(columns={"dlt_core" : "LACE_core", 
                                "dlt_full" : "LACE_full",
                                "Δ dlt_core" : "Δ LACE_core",
                                "Δ dlt_full" : "Δ LACE_full"})

    plot_positive_deltas(df, delta_output_path, dataset_name)
    plot_correlations(df, correlation_output_path, dataset_name)



if __name__ == "__main__":
    fire.Fire(plot)
    
