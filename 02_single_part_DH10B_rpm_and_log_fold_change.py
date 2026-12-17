"""Step 2. Converted from the notebook of the same name.

The install and mount lines are commented out, and the Drive
folders it read from are now reads/ beside this script. It
needs the read deposit, not the tables.
"""

# !pip install pysam pandas matplotlib    # notebook shell line


import pysam
import pandas as pd
import matplotlib.pyplot as plt

# Function to process BAM files and filter alignments
def process_bam(file_path, min_coverage=90, min_accuracy=90):
    alignments = []
    with pysam.AlignmentFile(file_path, "rb") as bam:
        for read in bam:
            if not read.is_unmapped:
                ref_name = bam.get_reference_name(read.reference_id)
                aln_len = read.query_alignment_length
                ref_len = bam.get_reference_length(ref_name)
                matches = read.get_cigar_stats()[0][0]  # Matches from CIGAR
                accuracy = (matches / aln_len) * 100 if aln_len > 0 else 0
                coverage = (aln_len / ref_len) * 100 if ref_len > 0 else 0

                # Filter by coverage and accuracy
                if coverage >= min_coverage and accuracy >= min_accuracy:
                    alignments.append({
                        "reference": ref_name,
                        "aln_len": aln_len,
                        "ref_len": ref_len,
                        "coverage": coverage,
                        "accuracy": accuracy,
                    })

    return pd.DataFrame(alignments)

# The aligned reads, under reads/ beside this script.
bam_files = {
    "Start": "reads/DH10B/DH10B_start.sorted.aligned.bam",
    "End_1": "reads/DH10B/DH10B_end_1.sorted.aligned.bam",
    "End_2": "reads/DH10B/DH10B_end_2.sorted.aligned.bam",
    "End_3": "reads/DH10B/DH10B_end_3.sorted.aligned.bam",
}

# Process BAM files
filtered_data = {}
for sample, file_path in bam_files.items():
    filtered_data[sample] = process_bam(file_path)
    filtered_data[sample].to_csv(f"{sample}_filtered.csv", index=False)

# Combine and calculate RPM
def calculate_rpm(dataframes):
    counts_list = []
    for sample, df in dataframes.items():
        counts = df["reference"].value_counts()
        total_reads = counts.sum()
        rpm = (counts * 1e6) / total_reads
        counts_list.append(pd.DataFrame({"reference": counts.index, sample: rpm}))
    return pd.concat(counts_list, axis=1).fillna(0).set_index("reference")

rpm_df = calculate_rpm(filtered_data)
rpm_df.to_csv("reads/DH10B/DH10B_RPM_results.csv")


# Ensure the index is a string
rpm_df.index = rpm_df.index.astype(str)

# Debug: Check the DataFrame structure
print("RPM DataFrame structure:")
print(rpm_df.head())
print(rpm_df.dtypes)

# Plot RPM values
plt.figure(figsize=(8, 6), dpi=300)
for sample in bam_files.keys():
    if sample in rpm_df.columns:  # Check if sample exists in the DataFrame
        plt.scatter(rpm_df.index, rpm_df[sample], s=50, alpha=0.5, label=sample)

plt.xlabel("Plasmids")
plt.xticks([])
plt.ylabel("Reads Per Million (RPM)")
plt.title("Reads Per Million (RPM) at the Start and End of the Assay")
plt.legend()
plt.grid(axis="y")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("reads/DH10B/DH10B_RPM_plot.png")
plt.show()


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the RPM results into a DataFrame
rpm_df_path = "reads/DH10B/DH10B_RPM_results.csv"
rpm_df = pd.read_csv(rpm_df_path, index_col=0)  # Load CSV and set the first column as the index

# Calculate Log Fold Change (LFC)
def calculate_lfc(rpm_df):
    """
    Calculate log fold changes (LFC) between the 'Start' and each 'End' repeat.
    Returns a DataFrame with LFCs and their averages.
    """
    lfc_df = rpm_df.copy()
    for end_sample in ["End_1", "End_2", "End_3"]:
        if end_sample in lfc_df.columns:
            # Calculate LFC for each End repeat
            lfc_df[f"LFC_{end_sample}"] = np.log2((lfc_df[end_sample] + 1) / (lfc_df["Start"] + 1))

    # Calculate the average LFC across repeats
    lfc_columns = [col for col in lfc_df.columns if col.startswith("LFC_End")]
    lfc_df["Average_LFC"] = lfc_df[lfc_columns].mean(axis=1)

    return lfc_df

# Apply the function to calculate LFC
lfc_df = calculate_lfc(rpm_df)

# Save LFC results to a CSV file
lfc_csv_path = "reads/DH10B/DH10B_LFC_results.csv"
lfc_df.to_csv(lfc_csv_path)
print(f"LFC results saved to: {lfc_csv_path}")

# Plot LFC values
plt.figure(figsize=(10, 6), dpi=300)

# Plot LFC for each repeat
for lfc_col in [col for col in lfc_df.columns if col.startswith("LFC_End")]:
    plt.scatter(lfc_df.index, lfc_df[lfc_col], s=50, alpha=0.5, label=lfc_col)

# Plot the average LFC
plt.scatter(lfc_df.index, lfc_df["Average_LFC"], s=100, alpha=0.7, label="Average_LFC", marker='x', color='red')

plt.xlabel("Plasmids")
plt.xticks([])
plt.ylabel("Log Fold Change (LFC)")
plt.title("Log Fold Change (LFC) Between Start and End Repeats")
plt.legend()
plt.grid(axis="y")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("reads/DH10B/DH10B_LFC_plot.png")
plt.show()


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the RPM results into a DataFrame
rpm_df_path = "reads/DH10B/DH10B_RPM_results.csv"
rpm_df = pd.read_csv(rpm_df_path, index_col=0)  # Load CSV and set the first column as the index

# Calculate Log Fold Change (LFC)
def calculate_lfc(rpm_df):
    """
    Calculate log fold changes (LFC) between the 'Start' and each 'End' repeat.
    Returns a DataFrame with LFCs and their averages.
    """
    lfc_df = rpm_df.copy()
    for end_sample in ["End_1", "End_2", "End_3"]:
        if end_sample in lfc_df.columns:
            # Calculate LFC for each End repeat
            lfc_df[f"LFC_{end_sample}"] = np.log2((lfc_df[end_sample] + 1) / (lfc_df["Start"] + 1))

    # Calculate the average LFC across repeats and standard deviation
    lfc_columns = [col for col in lfc_df.columns if col.startswith("LFC_End")]
    lfc_df["Average_LFC"] = lfc_df[lfc_columns].mean(axis=1)
    lfc_df["LFC_StdDev"] = lfc_df[lfc_columns].std(axis=1)

    return lfc_df

# Apply the function to calculate LFC
lfc_df = calculate_lfc(rpm_df)

# Save LFC results to a CSV file
lfc_csv_path = "reads/DH10B/DH10B_LFC_results.csv"
lfc_df.to_csv(lfc_csv_path)
print(f"LFC results saved to: {lfc_csv_path}")

# Plot Average LFC with error bars
plt.figure(figsize=(10, 6), dpi=300)

plt.errorbar(
    lfc_df.index,
    lfc_df["Average_LFC"],
    yerr=lfc_df["LFC_StdDev"],
    fmt='o',
    ecolor='gray',
    elinewidth=1,
    capsize=3,
    label="Average LFC with StdDev",
    color='blue'
)

plt.xlabel("Plasmids")
plt.xticks([])
plt.ylabel("Log Fold Change (LFC)")
plt.title("Average Log Fold Change (LFC) Between Start and End Repeats")
plt.legend()
plt.grid(axis="y")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("reads/DH10B/LFC_plot_with_error_bars.png")
plt.show()


# Load plasmid size data
size_df_path = "reads/MTK Plasmid Information.csv"
size_df = pd.read_csv(size_df_path)  # Load CSV

# Ensure 'Plasmid' column is set as index
size_df.set_index("Plasmid", inplace=True)

# Clean the 'reference' column in LFC results
lfc_df.reset_index(inplace=True)
lfc_df.rename(columns={"index": "reference"}, inplace=True)
lfc_df["reference"] = lfc_df["reference"].str.extract(r"'(.*?)'")
lfc_df.set_index("reference", inplace=True)

# Merge LFC data with plasmid size data
merged_df = lfc_df.merge(size_df, left_index=True, right_index=True)


# Remove MTK3_020 from the DataFrame
filtered_merged_df = merged_df[merged_df.index != "MTK3_020"]

# Plot LFC vs Plasmid Size
plt.figure(figsize=(8, 6), dpi=300)
plt.scatter(
    merged_df["Size"],
    merged_df["Average_LFC"],
    alpha=0.7,
    edgecolors="k",
    label="Plasmids",
)

plt.xlabel("Plasmid Size (bp)")
plt.ylabel("Average Log Fold Change (LFC)")
plt.title("LFC vs Plasmid Size")
plt.grid()
plt.tight_layout()
plt.savefig("reads/DH10B/DH10B_LFC_vs_Size_Scatter.png")
plt.show()


# Calculate Pearson correlation between Size and Average LFC
correlation = merged_df["Size"].corr(merged_df["Average_LFC"])
print(f"Correlation between plasmid size and Average LFC: {correlation:.2f}")
