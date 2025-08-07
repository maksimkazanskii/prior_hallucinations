def count_rows(file_path):
    """
    Counts the number of rows in a CSV file, excluding the header.

    Parameters:
        file_path (str): Path to the CSV file.

    Returns:
        int: Number of data rows (excluding header).
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f) - 1  # Subtract 1 for the header

# Пример использования
if __name__ == '__main__':
    file_path = '/Users/maksimkazanskii2/Desktop/prior_data/predictions/resnet50.csv'
    num_rows = count_rows(file_path)
    print(f'Number of rows: {num_rows}')