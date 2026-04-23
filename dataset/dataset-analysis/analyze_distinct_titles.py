import pandas as pd

# Load the dataset
csv_path = "dataset-creation-scripts/DuplicatesInExtendedBallroom/tracks_cleaned.csv"
df = pd.read_csv(csv_path)

# Display basic information
print(f"Total number of rows: {len(df)}")
print(f"\nColumns in the dataset: {list(df.columns)}")

# Check if there's a 'title' column (or similar)
title_column = None
for col in df.columns:
    if 'title' in col.lower():
        title_column = col
        break

if title_column:
    print(f"\nUsing column: '{title_column}'")

    # Count distinct titles
    distinct_titles = df[title_column].nunique()
    total_rows = len(df)

    print(f"\nTotal tracks in dataset: {total_rows}")
    print(f"Distinct titles: {distinct_titles}")
    print(f"Duplicate titles: {total_rows - distinct_titles}")
    print(f"Percentage of distinct titles: {(distinct_titles / total_rows * 100):.2f}%")

    # Show most common titles
    print("\n=== Top 10 most frequent titles ===")
    title_counts = df[title_column].value_counts().head(10)
    for title, count in title_counts.items():
        print(f"{count}x - {title}")

    # Show some statistics
    print(f"\n=== Title duplication statistics ===")
    duplicated_titles = df[title_column].value_counts()
    unique_only = (duplicated_titles == 1).sum()
    print(f"Titles appearing only once: {unique_only}")
    print(f"Titles appearing multiple times: {distinct_titles - unique_only}")

    max_duplicates = duplicated_titles.max()
    most_duplicated = duplicated_titles.idxmax()
    print(f"Most duplicated title: '{most_duplicated}' ({max_duplicates} times)")

    # Analyze cross-category duplicates
    print("\n" + "="*60)
    print("=== CROSS-CATEGORY DUPLICATE ANALYSIS ===")
    print("="*60)

    # Find the genre/category column
    genre_column = None
    for col in df.columns:
        if col.lower() in ['genre', 'category', 'dance', 'style', 'class']:
            genre_column = col
            break

    if genre_column:
        print(f"\nUsing genre column: '{genre_column}'")

        # Group by title and count unique genres
        title_genre_analysis = df.groupby(title_column)[genre_column].agg([
            ('num_occurrences', 'count'),
            ('num_genres', 'nunique'),
            ('genres', lambda x: list(x.unique()))
        ]).reset_index()

        # Find titles in multiple genres
        cross_category = title_genre_analysis[title_genre_analysis['num_genres'] > 1]

        # Count total tracks that are cross-category duplicates
        cross_category_track_count = cross_category['num_occurrences'].sum()

        print(f"\nTitles appearing in multiple dance categories: {len(cross_category)}")
        print(f"Total tracks with cross-category duplicate titles: {cross_category_track_count}")
        print(f"Percentage of all tracks: {(cross_category_track_count / total_rows * 100):.2f}%")

        # Show distribution
        print(f"\n=== Distribution of genres per title ===")
        genre_dist = title_genre_analysis['num_genres'].value_counts().sort_index()
        for num_genres, count in genre_dist.items():
            total_tracks = title_genre_analysis[title_genre_analysis['num_genres'] == num_genres]['num_occurrences'].sum()
            print(f"Titles in {num_genres} genre(s): {count} titles ({total_tracks} total tracks)")

        # Show top cross-category duplicates
        print(f"\n=== Top 15 cross-category duplicate titles ===")
        cross_category_sorted = cross_category.sort_values('num_occurrences', ascending=False).head(15)
        for _, row in cross_category_sorted.iterrows():
            genres_str = ", ".join(row['genres'])
            print(f"{row['num_occurrences']}x in {row['num_genres']} genres - '{row[title_column]}'")
            print(f"   Genres: {genres_str}")

        # Additional statistics
        print(f"\n=== Cross-category statistics ===")
        if len(cross_category) > 0:
            avg_genres = cross_category['num_genres'].mean()
            max_genres = cross_category['num_genres'].max()
            title_with_max_genres = cross_category.loc[cross_category['num_genres'].idxmax(), title_column]
            genres_of_max = cross_category.loc[cross_category['num_genres'].idxmax(), 'genres']

            print(f"Average number of genres per cross-category title: {avg_genres:.2f}")
            print(f"Maximum genres for a single title: {max_genres}")
            print(f"Title in most genres: '{title_with_max_genres}'")
            print(f"   Appears in: {', '.join(genres_of_max)}")
    else:
        print(f"\nNo genre/category column found. Available columns: {df.columns.tolist()}")

else:
    print("\nNo 'title' column found. Available columns:")
    print(df.columns.tolist())
    print("\nFirst few rows:")
    print(df.head())

