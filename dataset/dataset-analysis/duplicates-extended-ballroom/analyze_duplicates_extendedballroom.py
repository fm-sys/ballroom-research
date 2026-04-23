import xml.etree.ElementTree as ET
import pandas as pd
from pathlib import Path
import re
from tqdm import tqdm

def extract_id_from_path(path):
    """Extract song ID from file path like 'Chacha/100701.mp3' -> '100701'"""
    match = re.search(r'(\d+)\.mp3', path)
    return match.group(1) if match else None

def extract_duplicate_pairs_from_xml(xml_file):
    """Extract all duplicate pairs from the XML file, grouped by type"""
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Store pairs by type
    duplicate_pairs_by_type = {
        'version': set(),
        'exact': set(),
        'time': set(),
        'karaoke': set()
    }

    # Iterate through all songs with progress bar
    print("Extracting duplicates from XML...")
    for song in tqdm(list(root.iter('song')), desc="Processing songs"):
        song_id = song.get('id')

        # Check for all types of duplicates
        for dup_type in ['version', 'exact', 'time', 'karaoke']:
            duplicates = song.findall(dup_type)
            for dup in duplicates:
                dup_id = dup.get('id')
                # Create normalized pair (smaller ID first to avoid duplicates like (42,101) and (101,42))
                pair = tuple(sorted([song_id, dup_id]))
                duplicate_pairs_by_type[dup_type].add(pair)

    return duplicate_pairs_by_type

def load_high_similarity_pairs(csv_file, threshold=0.65):
    """Load CSV file and extract only pairs with similarity >= threshold"""
    print(f"\nLoading CSV and filtering pairs with similarity >= {threshold}...")
    df = pd.read_csv(csv_file)

    total_pairs = len(df)
    print(f"Total pairs in CSV: {total_pairs}")

    # Filter by threshold FIRST (before expensive ID extraction)
    print(f"Filtering pairs with similarity >= {threshold}...")
    df_high = df[df['similarity'] >= threshold].copy()
    print(f"Found {len(df_high)} pairs above threshold")

    # Extract IDs using vectorized operations - only for filtered rows
    print("Extracting IDs from file paths...")
    df_high['id_a'] = df_high['fileA'].str.extract(r'(\d+)\.mp3')[0]
    df_high['id_b'] = df_high['fileB'].str.extract(r'(\d+)\.mp3')[0]

    # Filter out rows where IDs couldn't be extracted
    df_high = df_high.dropna(subset=['id_a', 'id_b'])

    # Normalize pairs (smaller ID first) - vectorized
    print("Normalizing pair IDs...")
    df_high['pair'] = df_high.apply(lambda row: tuple(sorted([row['id_a'], row['id_b']])), axis=1)

    # Convert to dictionary (pair -> similarity)
    high_similarity_pairs = dict(zip(df_high['pair'], df_high['similarity']))

    print(f"Final count: {len(high_similarity_pairs)} unique pairs with similarity >= {threshold}")

    return high_similarity_pairs, total_pairs

def analyze_duplicates(xml_file, csv_file, threshold=0.65):
    """Main analysis function"""
    print(f"Extracting duplicate pairs from XML file: {xml_file}")
    xml_duplicates_by_type = extract_duplicate_pairs_from_xml(xml_file)

    # Calculate total XML duplicates
    total_xml_duplicates = sum(len(pairs) for pairs in xml_duplicates_by_type.values())

    print(f"\nDuplicate pairs found in XML by type:")
    for dup_type, pairs in xml_duplicates_by_type.items():
        print(f"  - {dup_type}: {len(pairs)}")
    print(f"  - TOTAL: {total_xml_duplicates}")

    # Load high similarity pairs from CSV
    high_similarity_pairs, total_csv_pairs = load_high_similarity_pairs(csv_file, threshold)
    print(f"\nTotal pairs in CSV: {total_csv_pairs}")
    print(f"Pairs in CSV with similarity >= {threshold}: {len(high_similarity_pairs)}")

    # Analyze matches per duplicate type
    print(f"\nAnalyzing matches between XML duplicates and high-similarity CSV pairs...")

    matches_by_type = {
        'version': [],
        'exact': [],
        'time': [],
        'karaoke': []
    }

    total_matches = 0

    for dup_type, xml_pairs in xml_duplicates_by_type.items():
        for pair in tqdm(xml_pairs, desc=f"Checking {dup_type} pairs"):
            if pair in high_similarity_pairs:
                similarity = high_similarity_pairs[pair]
                matches_by_type[dup_type].append((pair, similarity))
                total_matches += 1

    # Print results
    print(f"\n{'='*70}")
    print(f"ANALYSIS RESULTS (Threshold: {threshold})")
    print(f"{'='*70}")
    print(f"\nTotal pairs in CSV: {total_csv_pairs}")
    print(f"Total pairs in CSV with similarity >= {threshold}: {len(high_similarity_pairs)}")
    print(f"\nTotal XML duplicate pairs: {total_xml_duplicates}")
    print(f"XML duplicate pairs matching high-similarity CSV pairs: {total_matches}")

    if total_xml_duplicates > 0:
        percentage = (total_matches / total_xml_duplicates) * 100
        print(f"Percentage of XML duplicates with similarity >= {threshold}: {percentage:.2f}%")

    print(f"\n{'='*70}")
    print(f"MATCHES BY DUPLICATE TYPE:")
    print(f"{'='*70}")

    for dup_type in ['version', 'exact', 'time', 'karaoke']:
        xml_count = len(xml_duplicates_by_type[dup_type])
        match_count = len(matches_by_type[dup_type])

        print(f"\n{dup_type.upper()}:")
        print(f"  Total in XML: {xml_count}")
        print(f"  Pairs with similarity >= {threshold}: {match_count}")

        if xml_count > 0:
            percentage = (match_count / xml_count) * 100
            print(f"  Percentage: {percentage:.2f}%")

        # Show examples
        if match_count > 0:
            print(f"  Examples (showing up to 5):")
            for i, (pair, sim) in enumerate(sorted(matches_by_type[dup_type], key=lambda x: x[1], reverse=True)[:5]):
                print(f"    {i+1}. IDs {pair[0]} <-> {pair[1]}: similarity = {sim:.4f}")

    # Save detailed results to CSV
    output_file = Path(csv_file).parent / "duplicate_analysis_results.csv"
    results_data = []

    for dup_type, matches in matches_by_type.items():
        for pair, similarity in matches:
            results_data.append({
                'duplicate_type': dup_type,
                'id_a': pair[0],
                'id_b': pair[1],
                'similarity': similarity
            })

    results_df = pd.DataFrame(results_data)
    results_df = results_df.sort_values(['duplicate_type', 'similarity'], ascending=[True, False])
    results_df.to_csv(output_file, index=False)
    print(f"\nDetailed results saved to: {output_file}")

    return {
        'total_csv_pairs': total_csv_pairs,
        'high_similarity_csv_pairs': len(high_similarity_pairs),
        'total_xml_pairs': total_xml_duplicates,
        'total_matches': total_matches,
        'matches_by_type': {k: len(v) for k, v in matches_by_type.items()}
    }

if __name__ == "__main__":
    xml_file = "extendedballroom_v1.1.xml"
    csv_file = "2016_duplicates.csv"

    results = analyze_duplicates(xml_file, csv_file, threshold=0.65)

