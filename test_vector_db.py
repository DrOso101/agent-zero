from python.helpers.vector_db import VectorDB
from python.helpers.log import Log
from langchain_core.embeddings import FakeEmbeddings

logger = Log()
embeddings = FakeEmbeddings(size=128)
db = VectorDB(logger, embeddings, in_memory=True)

# Test insert
id1 = db.insert_text("hello")
id2 = db.insert_text("world")

# Make sure it can be searched
results = db.search_similarity("hello")
assert len(results) > 0

# Test delete valid
num_deleted = db.delete_documents_by_ids([id1])
assert num_deleted == 1

# Test delete invalid
num_deleted_invalid = db.delete_documents_by_ids([id1, "nonexistent"])
assert num_deleted_invalid == 0 # id1 was already deleted

print("Custom tests passed!")
