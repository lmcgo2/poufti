import yaml
import time

from pathlib import Path

from poufti.io import parse_pipeline_args, parse_experiment_folder, save_dataset

from poufti.pipeline import load_models, process_dataset


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def main():
    start = time.time()
    print("\nStarting cell tracking pipeline...\n")

    package_dir = Path(__file__).resolve().parent
    project_root = package_dir.parents[1]
    
    # grab both paths from the terminal command
    experiment_dir, config_path = parse_pipeline_args()
    
    # load the YAML configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"Loaded configuration from {config_path.name}")

    # initialize models
    cellpose_model, spotiflow_model, lt = load_models(config, project_root)
    
    # parse the folder into logical Dataset pairs
    datasets = parse_experiment_folder(experiment_dir, config["image_prefix"], config["movie_prefix"])

    if not datasets:
        print("Exiting pipeline. No valid datasets to process.")
        return

    processed_dataset = []
    
    # process each dataset
    for data in datasets:
        print(f"\n--- Processing Dataset {data.dataset_id} ---")
        
        processed_data = process_dataset(data, config, cellpose_model, spotiflow_model, lt)
        
        processed_dataset.append(processed_data)
        
        print(f"--- Successfully Processed Dataset {data.dataset_id} ---")
        
    save_dataset(processed_dataset, config["save_path"], experiment_dir.name)
            
    print("\nAnalysis complete!")
    print(f"total duration: {time.time() - start} seconds\n")

if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------