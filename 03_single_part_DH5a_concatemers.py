"""Step 3. Converted from the notebook of the same name.

The install and mount lines are commented out, and the Drive
folders it read from are now reads/ beside this script. It
needs the read deposit, not the tables.
"""

# !pip install pysam pandas matplotlib Bio    # notebook shell line


# If running in a fresh notebook, you might need to pip‐install these first:
# !pip install pysam pandas numpy matplotlib biopython

import pysam
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from Bio import SeqIO

# ──────── 1. INPUT PATHS ─────────────────────────────────────────────────────

# Paths to your BAM files:
bam_files = {
    "Start":   "reads/DH5a/DH5a_start.sorted.aligned.bam",
    "End_1":   "reads/DH5a/DH5a_end_1.sorted.aligned.bam",
    "End_2":   "reads/DH5a/DH5a_end_2.sorted.aligned.bam",
    "End_3":   "reads/DH5a/DH5a_end_3.sorted.aligned.bam"
}

# Path to the reference FASTA:
reference_fasta = "reads/mtk_part_sequences.fasta"


# ──────── 2. LOAD & ADJUST REFERENCE LENGTHS ─────────────────────────────────

# Read each contig/header from the FASTA, record its length, then compute
# adjusted_ref_len = ref_len + 1873 (backbone size).
reference_data = []
for rec in SeqIO.parse(reference_fasta, "fasta"):
    reference_data.append({
        "region":    rec.id,
        "ref_len":   len(rec.seq)
    })

reference_df = pd.DataFrame(reference_data)
reference_df["adjusted_ref_len"] = reference_df["ref_len"] + 1873


# ──────── 3. FUNCTION TO EXTRACT (region, read_length) ───────────────────────

def calculate_read_lengths(bam_path):
    """
    Opens a BAM and returns a DataFrame with one row per aligned read:
      - region: the reference_name (i.e. plasmid/contig)
      - sequence_length: length of the query_sequence
    """
    bam = pysam.AlignmentFile(bam_path, "rb")
    records = []
    for aln in bam:
        if aln.query_sequence and aln.reference_name:
            records.append({
                "region":           aln.reference_name,
                "sequence_length":  len(aln.query_sequence)
            })
    bam.close()
    return pd.DataFrame(records)


# ──────── 4. PROCESS EACH BAM ─────────────────────────────────────────────────

# We'll build a dictionary-of‐DataFrames containing, for each BAM:
#   (a) total_reads_per_region
#   (b) concatemer_counts_per_region
#   (c) concatemer_percentage_per_region  [= concatemer_counts/total_counts * 100]
#   (d) mean_fold_increase_concatermers_per_region  [= mean(seq_len/adjusted_ref_len) over concatemers]
#
# Internally, to get (c) and (d), we merge the “all-reads” DataFrame with reference_df,
# then flag is_concatemer = (seq_len ≥ 2×adjusted_ref_len).
# Finally we groupby region.

all_total_reads = {}         # key→Series: total read count per region
all_concatemer_counts = {}   # key→Series: # concatemers per region
all_concatemer_pct = {}      # key→Series: concatemer % per region
all_fold_increase = {}       # key→Series: mean fold-increase among concatemers

for label, bam_path in bam_files.items():
    # 1) Get DataFrame of all reads:
    read_df = calculate_read_lengths(bam_path)
    if read_df.empty:
        # If no reads at all, we still need empty Series placeholders
        all_total_reads[label]       = pd.Series(dtype=int)
        all_concatemer_counts[label] = pd.Series(dtype=int)
        all_concatemer_pct[label]    = pd.Series(dtype=float)
        all_fold_increase[label]     = pd.Series(dtype=float)
        continue

    # 2) Merge with reference_df to bring in adjusted_ref_len
    merged = pd.merge(
        read_df,
        reference_df[["region", "adjusted_ref_len"]],
        on="region",
        how="inner"
    )

    # 3) Flag concatemers: a read is a concatemer if seq_len ≥ 2×adj_ref_len
    merged["is_concatemer"] = merged["sequence_length"] >= (2 * merged["adjusted_ref_len"])

    # 4) Total reads per region:
    total_counts = merged.groupby("region").size()
    all_total_reads[label] = total_counts

    # 5) Concatemer counts per region:
    concat_counts = merged.groupby("region")["is_concatemer"].sum().astype(int)
    all_concatemer_counts[label] = concat_counts

    # 6) Concatemer percentage per region:
    pct = (concat_counts / total_counts * 100).fillna(0)
    all_concatemer_pct[label] = pct

    # 7) Among concatemers only, compute fold = seq_len / adjusted_ref_len,
    #    then average by region.
    concatemers_only = merged[merged["is_concatemer"]].copy()
    if not concatemers_only.empty:
        concatemers_only["fold_increase"] = (
            concatemers_only["sequence_length"] / concatemers_only["adjusted_ref_len"]
        )
        fold_mean = concatemers_only.groupby("region")["fold_increase"].mean()
    else:
        fold_mean = pd.Series(dtype=float)

    all_fold_increase[label] = fold_mean


# ──────── 5. BUILD DATAFRAMES FOR “TOTALS” & “PERCENTAGES” ─────────────────────

# 5a) Total reads (region × label):
region_total_reads_df = pd.DataFrame(all_total_reads).fillna(0).astype(int)

# 5b) Concatemer counts:
region_concat_counts_df = pd.DataFrame(all_concatemer_counts).fillna(0).astype(int)

# 5c) Concatemer percentage:
region_concat_pct_df = pd.DataFrame(all_concatemer_pct).fillna(0)

# 5d) Mean fold‐increase among concatemers:
region_fold_increase_df = pd.DataFrame(all_fold_increase).fillna(0)


# ──────── 6. “AVERAGE END‐REPEAT” & STD FOR CONCATEMER % ───────────────────────

# We want: for each region, compute mean & std of [End_1, End_2, End_3] concatemer %.
ends_pct = region_concat_pct_df[["End_1", "End_2", "End_3"]]

avg_end_pct = ends_pct.mean(axis=1).rename("Average_End_Concatemer_%")
std_end_pct = ends_pct.std(axis=1).rename("Std_End_Concatemer_%")

# Add these two rows to a new DataFrame (or append as extra columns):
end_pct_stats = pd.concat([avg_end_pct, std_end_pct], axis=1)


# ──────── 7. CONCATEMER % CHANGE (End_i − Start) & ITS AVERAGE ± STD ────────────

# For each “End_i,” compute delta_i = End_i_pct − Start_pct
delta_end1 = region_concat_pct_df["End_1"] - region_concat_pct_df["Start"]
delta_end2 = region_concat_pct_df["End_2"] - region_concat_pct_df["Start"]
delta_end3 = region_concat_pct_df["End_3"] - region_concat_pct_df["Start"]

# Combine those three into a DataFrame:
delta_df = pd.DataFrame({
    "Δ_End_1_vs_Start": delta_end1,
    "Δ_End_2_vs_Start": delta_end2,
    "Δ_End_3_vs_Start": delta_end3
})

# Now compute average & std of those three Δ’s for each region:
avg_delta = delta_df.mean(axis=1).rename("Avg_Concatemer_%_Change")
std_delta = delta_df.std(axis=1).rename("Std_Concatemer_%_Change")

concat_change_stats = pd.concat([avg_delta, std_delta], axis=1)


# ──────── 8. “AVERAGE END‐REPEAT” & STD FOR FOLD‐INCREASE (concatemers only) ────

# We already have region_fold_increase_df with columns [Start, End_1, End_2, End_3].
# We only want to compute “avg” & “std” across (End_1,End_2,End_3).
ends_fold = region_fold_increase_df[["End_1", "End_2", "End_3"]]

avg_end_fold = ends_fold.mean(axis=1).rename("Average_End_Fold_Inc")
std_end_fold = ends_fold.std(axis=1).rename("Std_End_Fold_Inc")

fold_stats = pd.concat([avg_end_fold, std_end_fold], axis=1)



# ──────── 9. COMPILE EVERYTHING INTO “SUMMARY” TABLE(S) ─────────────────────

# 9a) Concatemer % summary: start, each end, average‐end, std‐end, avg‐change, std‐change
concat_summary = pd.concat([
    region_concat_pct_df[["Start", "End_1", "End_2", "End_3"]],
    end_pct_stats,
    concat_change_stats
], axis=1)

# 9b) Fold‐increase summary (among concatemers only): start, each end, avg‐end ± std‐end
fold_summary = pd.concat([
    region_fold_increase_df[["Start", "End_1", "End_2", "End_3"]],
    fold_stats
], axis=1)


# (Optional) If you want to restrict to “plasmids whose Start or any End has ≥10% concatemers”:
high_concat = concat_summary[
    (concat_summary["Start"] >= 10) |
    (concat_summary["End_1"] >= 10) |
    (concat_summary["End_2"] >= 10) |
    (concat_summary["End_3"] >= 10)
].copy()


# ──────── 10. SAVE RESULTS TO CSV ──────────────────────────────────────────────

out_base = "reads/DH5a/concatemers/"

region_total_reads_df.to_csv(out_base + "DH5a_Total_Reads_per_Region.csv")
region_concat_counts_df.to_csv(out_base + "DH5a_Concatemer_Counts_per_Region.csv")
region_concat_pct_df.to_csv(out_base + "DH5a_Concatemer_Percentage_per_Region.csv")
region_fold_increase_df.to_csv(out_base + "DH5a_Fold_Increase_Concatemers_per_Region.csv")

concat_summary.to_csv(out_base + "DH5a_concatemer_percentage.csv")
fold_summary.to_csv(out_base + "DH5a_Fold_Increase_Summary_Concatemers.csv")

# If you want the high‐concat table as well:
high_concat.to_csv(out_base + "DH5a_High_Concatemer_Platforms.csv")


# ──────── 11. OPTIONAL PLOTTING ────────────────────────────────────────────────

# Plot 1: Concatemer % per Region (Start vs End repeats)
plt.figure(figsize=(12, 4))
region_concat_pct_df.plot(
    kind="bar",
    figsize=(12, 4),
    title="Concatemer % per Region (Start vs End repeats)"
)
plt.xlabel("Region")
plt.ylabel("Concatemer %")
plt.xticks(rotation=45, fontsize=8)
plt.legend(title="Repeat")
plt.tight_layout()
plt.show()

# Plot 2: Fold‐increase among concatemers per Region (Start vs End repeats)
plt.figure(figsize=(12, 4))
region_fold_increase_df.plot(
    kind="bar",
    figsize=(12, 4),
    title="Fold‐Increase (concatemers only) per Region (Start vs End repeats)"
)
plt.xlabel("Region")
plt.ylabel("Fold Increase")
plt.xticks(rotation=45, fontsize=8)
plt.legend(title="Repeat")
plt.tight_layout()
plt.show()

# Plot 3: Δ Concatemer % (End_i vs Start) per Region
plt.figure(figsize=(12, 4))
delta_df.plot(
    kind="bar",
    figsize=(12, 4),
    title="Change in Concatemer % (End repeats vs Start) per Region"
)
plt.xlabel("Region")
plt.ylabel("Δ Concatemer %")
plt.xticks(rotation=45, fontsize=8)
plt.legend(title="Δ Comparison")
plt.tight_layout()
plt.show()

# Plot 4: Average End‐Repeat Concatemer % (with error bars)
plt.figure(figsize=(12, 4))
ax = avg_end_pct.plot(
    kind="bar",
    yerr=std_end_pct,
    figsize=(12, 4),
    title="Average End‐Repeat Concatemer % per Region (± Std Dev)"
)
ax.set_xlabel("Region")
ax.set_ylabel("Average End‐Repeat Concatemer %")
plt.xticks(rotation=45, fontsize=8)
plt.tight_layout()
plt.show()

# Plot 5: Average End‐Repeat Fold‐Increase (with error bars)
plt.figure(figsize=(12, 4))
ax2 = avg_end_fold.plot(
    kind="bar",
    yerr=std_end_fold,
    figsize=(12, 4),
    title="Average End‐Repeat Fold‐Increase per Region (± Std Dev)"
)
ax2.set_xlabel("Region")
ax2.set_ylabel("Average End‐Repeat Fold Increase")
plt.xticks(rotation=45, fontsize=8)
plt.tight_layout()
plt.show()


# !pip install pysam pandas matplotlib Bio    # notebook shell line


import pysam
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from Bio import SeqIO

# Paths to the BAM files
bam_files = {
    "Start": "reads/DH5a/DH5a_start.sorted.aligned.bam",
    "End_1": "reads/DH5a/DH5a_end_1.sorted.aligned.bam",
    "End_2": "reads/DH5a/DH5a_end_2.sorted.aligned.bam",
    "End_3": "reads/DH5a/DH5a_end_3.sorted.aligned.bam"
}

# Path to the reference FASTA file
reference_fasta = 'reads/mtk_part_sequences.fasta'

# Load the reference size data from the FASTA file
reference_data = []
for record in SeqIO.parse(reference_fasta, "fasta"):
    reference_data.append({"region": record.id, "ref_len": len(record.seq)})
reference_df = pd.DataFrame(reference_data)
reference_df['adjusted_ref_len'] = reference_df['ref_len'] + 1873  # Add adjustment


# Function to calculate read lengths from BAM files
def calculate_read_lengths(bam_file_path):
    bam = pysam.AlignmentFile(bam_file_path, "rb")
    reads = [{'region': read.reference_name, 'sequence_length': len(read.query_sequence)}
             for read in bam if read.query_sequence and read.reference_name]
    return pd.DataFrame(reads)

# Initialize a dictionary to store results
results = {}

# Process each BAM file
for key, bam_file in bam_files.items():
    # Extract read lengths and alignments
    read_lengths_df = calculate_read_lengths(bam_file)

    # Merge with reference data
    merged_df = pd.merge(reference_df, read_lengths_df, on='region', how='inner')

    # Filter for sequences at least double the adjusted reference length
    merged_df = merged_df[merged_df['sequence_length'] > (merged_df['adjusted_ref_len'] * 2)]

    # Calculate size increase and fold increase using .loc to avoid warnings
    merged_df.loc[:, 'size_increase'] = merged_df['sequence_length'] - merged_df['adjusted_ref_len']
    merged_df.loc[:, 'fold_increase'] = merged_df['sequence_length'] / merged_df['adjusted_ref_len']

    # Store results
    results[key] = merged_df

# Combine data for comparison
combined_counts = {}
average_size_increase = {}
average_fold_increase = {}
concatemer_percentage = {}

for key, df in results.items():
    # Count the number of concatemers per region
    combined_counts[key] = df['region'].value_counts()

    # Calculate the average size increase per region
    average_size_increase[key] = df.groupby('region')['size_increase'].mean()

    # Calculate the average fold increase per region
    average_fold_increase[key] = df.groupby('region')['fold_increase'].mean()

    # Calculate the concatemer percentage per region
    concatemer_percentage[key] = (df['region'].value_counts() / len(df)) * 100

# Create DataFrames for counts, size increases, fold increases, and concatemer percentages
region_counts_df = pd.DataFrame(combined_counts).fillna(0).astype(int)
size_increase_df = pd.DataFrame(average_size_increase).fillna(0)
fold_increase_df = pd.DataFrame(average_fold_increase).fillna(0)
concatemer_percentage_df = pd.DataFrame(concatemer_percentage).fillna(0)


# Calculate average and standard deviation concatemer percentage for End_1, End_2, and End_3
end_concatemer_stats = concatemer_percentage_df[['End_1', 'End_2', 'End_3']].agg(['mean', 'std'])
concatemer_percentage_df.loc['Average_Concatemer_Percentage'] = end_concatemer_stats.loc['mean']
concatemer_percentage_df.loc['Std_Concatemer_Percentage'] = end_concatemer_stats.loc['std']

# Calculate concatemer percentage change between Start and average of End files
concatemer_avg_end = concatemer_percentage_df[['End_1', 'End_2', 'End_3']].mean(axis=1)
concatemer_percentage_change = concatemer_avg_end - concatemer_percentage_df['Start']
concatemer_percentage_df['Concatemer_Percentage_Change'] = concatemer_percentage_change

# Add average and standard deviation concatemer percentages to concatemer_percentage_df
concatemer_percentage_df['Average_End_Concatemer_Percentage'] = concatemer_avg_end
concatemer_percentage_df['Std_End_Concatemer_Percentage'] = concatemer_percentage_df[['End_1', 'End_2', 'End_3']].std(axis=1)

# Calculate average and standard deviation fold increase for End_1, End_2, and End_3
end_fold_increase_stats = fold_increase_df[['End_1', 'End_2', 'End_3']].agg(['mean', 'std'])
fold_increase_df.loc['Average_Fold_Increase'] = end_fold_increase_stats.loc['mean']
fold_increase_df.loc['Std_Fold_Increase'] = end_fold_increase_stats.loc['std']

# Identify plasmids with a percentage of reads that are concatemers above 10%
high_concatemer_df = concatemer_percentage_df[concatemer_percentage_df.mean(axis=1) > 10]

# Combine with average fold increase for selected plasmids
fold_increase_mean = fold_increase_df.mean(axis=1)
fold_increase_mean.name = 'Average_Fold_Increase'

# Ensure high_concatemer_df only has one column with percentage data
high_concatemer_df = high_concatemer_df.mean(axis=1).to_frame(name='Average_Concatemer_Percentage')

# Join the data correctly
summary_table = high_concatemer_df.join(fold_increase_mean, how='inner')


# Plot: Number of concatemers per region
region_counts_df.plot(kind='bar', figsize=(14, 5), color=['skyblue', 'lightgreen', 'coral', 'gold'])
plt.title('Number of Concatemer Plasmids per Region (Comparison)')
plt.xlabel('Region')
plt.ylabel('Count')
plt.xticks(rotation=45, fontsize=8)
plt.legend(title='File')
plt.tight_layout()
#plt.savefig('region_counts_comparison.png')
plt.show()

# Plot: Average increase in size per region
size_increase_df.plot(kind='bar', figsize=(18, 5), color=['skyblue', 'lightgreen', 'coral', 'gold'])
plt.title('Average Size Increase per Region (Comparison)')
plt.xlabel('Region')
plt.ylabel('Average Size Increase')
plt.xticks(rotation=45, fontsize=8)
plt.legend(title='File')
plt.tight_layout()
#plt.savefig('average_size_increase_comparison.png')
plt.show()

# Plot: Average fold increase per region
fold_increase_df.plot(kind='bar', figsize=(18, 5), color=['skyblue', 'lightgreen', 'coral', 'gold'])
plt.title('Average Fold Increase per Region (Comparison)')
plt.xlabel('Region')
plt.ylabel('Average Fold Increase')
plt.xticks(rotation=45, fontsize=8)
plt.legend(title='File')
plt.tight_layout()
#plt.savefig('fold_increase_comparison.png')
plt.show()

# Plot: Average concatemer percentage per region (excluding percentage change)
concatemer_percentage_df.drop(columns=['Concatemer_Percentage_Change'], errors='ignore').plot(
    kind='bar', figsize=(18, 5), color=['skyblue', 'lightgreen', 'coral', 'gold'])
plt.title('Average Concatemer Percentage per Region (Comparison)')
plt.xlabel('Region')
plt.ylabel('Concatemer Percentage')
plt.xticks(rotation=45, fontsize=8)
plt.legend(title='File')
plt.tight_layout()
#plt.savefig('concatemer_percentage_comparison.png')
plt.show()

# Print the table
print("Plasmids with >10% concatemer reads and their average fold increase:")
print(summary_table)



# Print the table
print("Plasmids with >10% concatemer reads and their average fold increase:")
print(summary_table)

# Save the consolidated results
region_counts_df.to_csv('reads/DH5a/DH5a_Concat_counts_comparison.csv')
size_increase_df.to_csv('reads/DH5a/DH5a_Concat_size_increase_comparison.csv')
fold_increase_df.to_csv('reads/DH5a/DH5a_Concat_fold_increase_comparison.csv')
concatemer_percentage_df.to_csv('reads/DH5a/DH5a_concatemer_percentage_comparison.csv')


print("Results and summary table have been saved.")


# Save the consolidated results
#region_counts_df.to_csv('reads/DH10B/DH10B_concat_comparison.csv')
#size_increase_df.to_csv('reads/DH10B/DH10B_size_increase_comparison.csv')

#print("Results and plots have been saved.")
