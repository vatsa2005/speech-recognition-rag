import lancedb
import os
import pandas as pd

current_file_dir = os.path.dirname(os.path.abspath(__file__))
uri = os.path.abspath(os.path.join(current_file_dir, "../../test_lancedb_data"))

db = lancedb.connect(uri)


def vector_search(vector):
    print(db.table_names())
    table = db.open_table("hi")
    print(table.schema)
    results = table.search(vector).limit(3).to_list()
    matched_text = [row["text"] for row in results]
    context_string = "\n\n".join(matched_text)
    print(context_string)
    return context_string


# For testing
# vector_search([0, 0, 1])
