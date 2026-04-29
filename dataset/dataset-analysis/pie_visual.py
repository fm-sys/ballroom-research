import matplotlib.pyplot as plt

values = [2136, 6091, 663, 214, 20140]

labels = [
    "Various Minor Dance Styles (2136)",
    "Name/Artist Duplicates (6091)",
    "Musical Similarity Duplicates (663)",
    "Click Tracks & Similar (214)",
    "Final Dataset (20140)"
]

explode = [0, 0, 0, 0, 0.1]

plt.figure(figsize=(9, 5))
plt.pie(
    values,
    labels=labels,
    startangle=120,
    explode=explode,
    labeldistance=1.15,
    pctdistance=0.8
)

plt.axis('equal')

plt.savefig('dataset_construction.png', dpi=300, bbox_inches='tight')
plt.savefig('dataset_construction.svg', dpi=300, bbox_inches='tight')