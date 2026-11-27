"""Persistent, tenant-scoped PostgreSQL document storage."""
import os
from contextlib import contextmanager
import psycopg

@contextmanager
def connection():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        yield conn

def initialize():
    with connection() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
            tenant TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL,
            PRIMARY KEY (tenant, id))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS chunks (tenant TEXT, doc_id TEXT, offset_pos INTEGER, body TEXT NOT NULL, embedding vector(1536) NOT NULL, PRIMARY KEY (tenant,doc_id,offset_pos), FOREIGN KEY (tenant,doc_id) REFERENCES documents(tenant,id) ON DELETE CASCADE)""")

def put(tenant, doc_id, body):
    with connection() as conn:
        conn.execute("""INSERT INTO documents (tenant,id,body) VALUES (%s,%s,%s)
            ON CONFLICT (tenant,id) DO UPDATE SET body=EXCLUDED.body""",
            (tenant,doc_id,body))
        conn.execute("DELETE FROM chunks WHERE tenant=%s AND doc_id=%s", (tenant,doc_id))

def get_all(tenant):
    with connection() as conn:
        return dict(conn.execute("SELECT id,body FROM documents WHERE tenant=%s", (tenant,)).fetchall())

def delete(tenant, doc_id):
    with connection() as conn:
        return conn.execute("DELETE FROM documents WHERE tenant=%s AND id=%s", (tenant,doc_id)).rowcount > 0

def vector_put(tenant, doc_id, body, chunks):
    with connection() as conn:
        conn.execute("""INSERT INTO documents (tenant,id,body) VALUES (%s,%s,%s)
            ON CONFLICT (tenant,id) DO UPDATE SET body=EXCLUDED.body""", (tenant,doc_id,body))
        conn.execute("DELETE FROM chunks WHERE tenant=%s AND doc_id=%s", (tenant,doc_id))
        for offset, text, vector in chunks:
            conn.execute("INSERT INTO chunks VALUES (%s,%s,%s,%s,%s::vector)", (tenant,doc_id,offset,text,str(vector)))

def vector_search(tenant, vector):
    with connection() as conn:
        return conn.execute("""SELECT 1-(embedding <=> %s::vector) AS score,doc_id,offset_pos,body
            FROM chunks WHERE tenant=%s ORDER BY embedding <=> %s::vector LIMIT 3""",
            (str(vector),tenant,str(vector))).fetchall()
