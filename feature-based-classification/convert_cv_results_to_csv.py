import json
import csv
import os
from pathlib import Path
from collections import defaultdict

# Define the comparison outputs directory
comparison_dir = Path(__file__).parent / "comparison_outputs"

# Get all JSON summary files
json_files = list(comparison_dir.glob("*_summary.json"))

def get_constant_parameters(all_cv_results):
    """
    Identify which config parameters have the same value across all CV results.
    Returns a set of parameter names that are constant.
    """
    if not all_cv_results:
        return set()

    constant_params = set()

    # Get all parameter names from the first config
    first_config = all_cv_results[0]["config"]
    all_param_names = set(first_config.keys())

    # Check each parameter
    for param in all_param_names:
        values = set()
        for result in all_cv_results:
            config = result["config"]
            if param in config:
                # Convert lists to tuples for comparison (since lists aren't hashable)
                value = config[param]
                if isinstance(value, list):
                    value = tuple(value)
                values.add(value)

        # If only one unique value, it's constant
        if len(values) == 1:
            constant_params.add(param)

    return constant_params

def convert_config_for_csv(config, constant_params):
    """
    Remove constant parameters and prepare config for CSV output.
    """
    filtered_config = {}
    for key, value in config.items():
        if key not in constant_params:
            filtered_config[key] = value
    return filtered_config

def process_json_file(json_path):
    """
    Process a single JSON summary file and create a CSV with CV results.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    model_name = data.get("model", json_path.stem)
    all_cv_results = data.get("all_cv_results", [])

    if not all_cv_results:
        print(f"No CV results found in {json_path.name}")
        return None

    # Find constant parameters
    constant_params = get_constant_parameters(all_cv_results)

    # Print info about constant parameters
    if constant_params:
        print(f"\nModel: {model_name}")
        print(f"Constant parameters (removed): {constant_params}")

    # Prepare data for CSV
    csv_data = []
    param_order = []  # Maintain parameter order from first config

    for result in all_cv_results:
        config = result["config"]
        mean_cv_score = result["mean_cv_score"]

        filtered_config = convert_config_for_csv(config, constant_params)

        # Record parameter order from first config
        if not param_order:
            param_order = [key for key in config.keys() if key not in constant_params]

        row = {"mean_cv_score": mean_cv_score}
        row.update(filtered_config)
        csv_data.append(row)

    # Use the order from the first config
    fieldnames = param_order + ["mean_cv_score"]

    # Create output CSV file
    output_path = comparison_dir / f"{model_name}_cv_results.csv"

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_data:
            # Format mean_cv_score with 4 decimal places
            row['mean_cv_score'] = f"{row['mean_cv_score']:.4f}"
            writer.writerow(row)

    print(f"Created: {output_path.name}")
    return {
        "model": model_name,
        "constant_params": constant_params,
        "rows": len(csv_data),
        "output_file": output_path
    }

# Process all JSON files
print("Converting CV results to CSV files...\n")
results = []

for json_file in sorted(json_files):
    result = process_json_file(json_file)
    if result:
        results.append(result)

print("\n" + "="*60)
print("Summary of Constant Parameters by Model:")
print("="*60)
for result in results:
    print(f"\n{result['model']}:")
    if result['constant_params']:
        for param in sorted(result['constant_params']):
            print(f"  - {param}")
    else:
        print("  (No constant parameters)")
    print(f"  Total CV results: {result['rows']}")

