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
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
            tenant TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL,
            PRIMARY KEY (tenant, id))""")

def put(tenant, doc_id, body):
    with connection() as conn:
        conn.execute("""INSERT INTO documents (tenant,id,body) VALUES (%s,%s,%s)
            ON CONFLICT (tenant,id) DO UPDATE SET body=EXCLUDED.body""",
            (tenant,doc_id,body))

def get_all(tenant):
    with connection() as conn:
        return dict(conn.execute("SELECT id,body FROM documents WHERE tenant=%s", (tenant,)).fetchall())

def delete(tenant, doc_id):
    with connection() as conn:
        return conn.execute("DELETE FROM documents WHERE tenant=%s AND id=%s", (tenant,doc_id)).rowcount > 0
