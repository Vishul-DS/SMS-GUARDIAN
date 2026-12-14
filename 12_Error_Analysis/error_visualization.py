"""
SMS-GUARDIAN
Advanced Error Analysis Visualization Module

This module provides reusable visualizations for:
1. Original vs tuned model errors.
2. False positives vs false negatives.
3. Frequently misclassified messages.
4. Message length and word count patterns.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
# 1. ORIGINAL VS TUNED MODEL ERROR COMPARISON

def plot_original_vs_tuned_errors(comparison_df, output_dir):
    """
    Compare original and tuned model errors.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(comparison_df))
    width = 0.35
    plt.figure(figsize=(14, 7))
    plt.bar(
        x - width / 2,
        comparison_df["Original_Errors"],
        width,
        label="Original Models"
    )
    plt.bar(
        x + width / 2,
        comparison_df["Tuned_Errors"],
        width,
        label="Tuned Models"
    )
    plt.xlabel("Models")
    plt.ylabel("Number of Errors")
    plt.title("Original vs Tuned Model Error Comparison")
    plt.xticks(
        x,
        comparison_df["Model"],
        rotation=60,
        ha="right"
    )
    plt.legend()
    plt.tight_layout()
    file_path = output_dir / "original_vs_tuned_errors.png"
    plt.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    return file_path
# 2. FALSE POSITIVES VS FALSE NEGATIVES

def plot_error_types(false_positives, false_negatives, output_dir):
    """
    Visualize false positives and false negatives.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    error_types = [
        "False Positives",
        "False Negatives"
    ]
    error_counts = [
        len(false_positives),
        len(false_negatives)
    ]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(error_types, error_counts)
    plt.xlabel("Error Type")
    plt.ylabel("Number of Errors")
    plt.title("False Positives vs False Negatives")
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            str(int(height)),
            ha="center",
            va="bottom"
        )
    plt.tight_layout()
    file_path = output_dir / "false_positive_vs_false_negative.png"
    plt.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    return file_path
# 3. MOST COMMONLY MISCLASSIFIED MESSAGES

def plot_difficult_messages(difficult_messages, output_dir):
    """
    Visualize the most frequently misclassified messages.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = difficult_messages.copy()
    data = data.sort_values(
        by="Models_Misclassified",
        ascending=True
    )
    labels = [
        str(message)[:45] + "..."
        if len(str(message)) > 45
        else str(message)
        for message in data["Message"]
    ]
    plt.figure(figsize=(12, 8))
    bars = plt.barh(
        labels,
        data["Models_Misclassified"]
    )
    plt.xlabel("Number of Models Misclassifying Message")
    plt.ylabel("Messages")
    plt.title("Most Frequently Misclassified Messages")
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f" {int(width)}",
            va="center"
        )
    plt.tight_layout()
    file_path = output_dir / "difficult_messages.png"
    plt.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    return file_path

# 4. MESSAGE PATTERN ANALYSIS

def plot_message_patterns(pattern_analysis, output_dir):
    """
    Compare average message length and word count
    among misclassified ham and spam messages.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pattern_analysis.groupby(
        "Message_Type"
    )[
        ["Message_Length", "Word_Count"]
    ].mean()
    # Average message length
    plt.figure(figsize=(8, 5))
    summary["Message_Length"].plot(
        kind="bar"
    )
    plt.xlabel("Message Type")
    plt.ylabel("Average Message Length")
    plt.title("Average Message Length of Misclassified Messages")
    plt.xticks(rotation=0)
    plt.tight_layout()
    length_path = output_dir / "average_message_length.png"
    plt.savefig(
        length_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    # Average word count
    plt.figure(figsize=(8, 5))
    summary["Word_Count"].plot(
        kind="bar"
    )

    plt.xlabel("Message Type")
    plt.ylabel("Average Word Count")
    plt.title("Average Word Count of Misclassified Messages")

    plt.xticks(rotation=0)
    plt.tight_layout()
    word_count_path = output_dir / "average_word_count.png"
    plt.savefig(
        word_count_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
    return length_path, word_count_path
# 5. GENERATE ALL VISUALIZATIONS

def generate_all_visualizations(
    comparison_df,
    false_positives,
    false_negatives,
    difficult_messages,
    pattern_analysis,
    output_dir
):
    """
    Generate and save all error analysis visualizations.
    """
    print("Generating error analysis visualizations...\n")
    paths = []
    paths.append(
        plot_original_vs_tuned_errors(
            comparison_df,
            output_dir
        )
    )
    paths.append(
        plot_error_types(
            false_positives,
            false_negatives,
            output_dir
        )
    )
    paths.append(
        plot_difficult_messages(
            difficult_messages,
            output_dir
        )
    )
    paths.extend(
        plot_message_patterns(
            pattern_analysis,
            output_dir
        )
    )
    print("\nAll visualizations generated successfully!")
    print("\nSaved files:")
    for path in paths:
        print(path)
    return paths