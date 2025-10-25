import argparse
import wfdb
import os

def download_mitbih(destination_folder: str, records=None):
    """
    Downloads the MIT-BIH Arrhythmia Database (or a subset) from PhysioNet.
    
    Parameters:
        destination_folder (str): Folder to store the downloaded dataset.
        records (list): Optional list of record names (e.g., ['100', '101']).
    """
    os.makedirs(destination_folder, exist_ok=True)

    print(f"📥 Downloading MIT-BIH Arrhythmia Database to '{destination_folder}' ...")

    if records:
        print(f"Downloading selected records: {records}")
        wfdb.dl_files('mitdb', dl_dir=destination_folder, records=records)
    else:
        print("Downloading entire dataset (~45 MB)...")
        wfdb.dl_database('mitdb', dl_dir=destination_folder)

    print("✅ Download complete.")
    print(f"Data saved in: {os.path.abspath(destination_folder)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MIT-BIH Arrhythmia Database from PhysioNet")

    parser.add_argument(
        "--path",
        type=str,
        default="MITBIH_data",
        help="Destination folder to save the dataset (default: MITBIH_data)"
    )

    parser.add_argument(
        "--records",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of record IDs to download (e.g., --records 100 101 102)"
    )

    args = parser.parse_args()
    download_mitbih(args.path, args.records)
