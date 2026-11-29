"""SQLite FTS5 and multi-probe random-hyperplane indexes for owner memory.

Plain SQL triggers also maintain the index when an older Telegram worker writes.
Only the embedding-to-bucket conversion needs Python. Those updates are queued
durably in the same transaction as the source write.
"""

import re
from collections import Counter
from functools import lru_cache

import numpy as np

ACTIVE = "m.status='ACTIVE' AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))"
NONFICTION = "COALESCE(json_extract(m.metadata,'$.group'),'profile')<>'fiction'"
STOP_WORDS = set(
    """
    a an the and as at by for from in is it my of on or that this to with user i me do does what
    how which where who why are was be when you your did have does would could should
    а в во и к на но о об от по под при с у из я мне меня мой мои моя моё это что где как
    какой какая какие каким ли над он она они его ее эту чем кто мне мы для пользователя
    какого какой каком какую сколько когда который куда пожалуйста какой-нибудь
    мен менің мені менде бұл және не қай қандай қалай ол туралы қанша қашан
""".split()  # noqa: SIM905
)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
BANDS = 8
BITS = 7


def terms(text):
    return list(
        dict.fromkeys(
            w for w in TOKEN.findall(text[:6000].casefold()) if w not in STOP_WORDS
        )
    )


def stem(word):
    if word.isascii():
        if word.endswith("ies") and len(word) > 4:
            return word[:-3]
        prefix = re.sub(r"(ing|ed|es|s)$", "", word)
        return prefix if len(prefix) >= 3 else word
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def expression(text):
    pieces = []
    for word in terms(text)[:32]:
        if len(word) < 3 or not word.isalpha():
            pieces.append(f'"{word}"')
            continue
        # Query-time expansion only. The original Unicode source is retained
        # in FTS for exact phrases and named entities.
        prefix = stem(word)
        pieces.append(f'"{prefix}"*')
        # unicode61 folds Latin diacritics but ё and е index separately.
        if "ё" in prefix:
            pieces.append(f'"{prefix.replace("ё", "е")}"*')
        elif "е" in prefix:
            pieces.append(f'"{prefix.replace("е", "ё", 1)}"*')
    return " OR ".join(pieces)


ENDINGS = sorted(
    set(
        """
    лардың лердің дардың дердің тардың тердің лары лері дары дері тары тері
    сының сінің нда нде нан нен дан ден тан тен ның нің дың дің тың тің
    лар лер дар дер тар тер сын сін ға ге қа ке да де та те ды ді ты ті ны ні
    ыми ими ами ями ая яя ого его ему ому ешь ете ются ется ить ать ять енье
    ие ия ию ое ые ые ой ей ы й ь й и а у я ю е о
""".split()  # noqa: SIM905
    ),
    key=lambda suffix: (-len(suffix), suffix),
)


@lru_cache(maxsize=4)
def _planes(dimensions):
    rng = np.random.Generator(np.random.PCG64(395107))
    return rng.standard_normal((BANDS, BITS, dimensions), dtype=np.float32)


def buckets(vector):
    if vector is None:
        return []
    values = np.asarray(vector, dtype=np.float32)
    if (
        values.ndim != 1
        or not 0 < values.size <= 8192
        or not np.all(np.isfinite(values))
        or not values.any()
    ):
        return []
    signs = np.einsum("ijk,k->ij", _planes(len(values)), values) >= 0
    return (signs @ (1 << np.arange(BITS))).tolist()


def install(db):
    # The trigger is a migration marker bound to the source table. If an
    # old backup utility recreates memories, also rebuild its derived index.
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='memory_v3_insert'"
    ).fetchone():
        return
    db.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS memory_v3_fts USING fts5(content,tokenize='unicode61',prefix='3 4 5')"
    )
    db.execute("CREATE TABLE IF NOT EXISTS memory_v3_pending(id INTEGER PRIMARY KEY)")
    db.execute("""CREATE TABLE IF NOT EXISTS memory_v3_vectors(
        dims INTEGER, band INTEGER, bucket INTEGER, id INTEGER,
        PRIMARY KEY(dims,band,bucket,id)) WITHOUT ROWID""")
    db.execute(
        "CREATE INDEX IF NOT EXISTS memory_v3_vectors_id ON memory_v3_vectors(id)"
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS memory_v3_content ON memories(content COLLATE NOCASE)"
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS memory_v3_kind ON memories(memory_type,status,id)"
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS memory_v3_revision ON memories(supersedes_id)"
    )
    db.execute("""CREATE INDEX IF NOT EXISTS memory_v3_expiry ON memories(julianday(expires_at))
                  WHERE status='ACTIVE' AND expires_at IS NOT NULL""")
    db.execute("""CREATE INDEX IF NOT EXISTS memory_v3_project
                  ON memories(json_extract(metadata,'$.project') COLLATE NOCASE,status,id)""")
    db.execute("""CREATE INDEX IF NOT EXISTS memory_v3_events ON memories(consolidated_at, julianday(created_at))
                  WHERE status='ACTIVE' AND memory_type='EVENT'""")
    db.execute("CREATE TABLE IF NOT EXISTS telegram_tombstones(hash TEXT PRIMARY KEY)")
    db.execute("""CREATE TABLE IF NOT EXISTS memory_v3_links(
        episode INTEGER, summary INTEGER, PRIMARY KEY(episode,summary)) WITHOUT ROWID""")
    db.execute(
        "CREATE INDEX IF NOT EXISTS memory_v3_summary ON memory_v3_links(summary)"
    )
    db.execute("DELETE FROM memory_v3_links")
    db.execute("""INSERT OR IGNORE INTO memory_v3_links SELECT value,m.id FROM memories m,
                  json_each(m.metadata,'$.episode_ids') WHERE type='integer'""")
    db.execute("DELETE FROM memory_v3_fts")
    db.execute("DELETE FROM memory_v3_vectors")
    db.execute("DELETE FROM memory_v3_pending")
    db.execute(
        "INSERT INTO memory_v3_fts(rowid,content) SELECT id,content FROM memories WHERE status='ACTIVE'"
    )
    db.execute(
        "INSERT INTO memory_v3_pending SELECT id FROM memories WHERE status='ACTIVE' AND embedding IS NOT NULL"
    )
    for name, action, sql in (
        (
            "insert",
            "INSERT",
            """
          INSERT INTO memory_v3_fts(rowid,content) SELECT NEW.id,NEW.content WHERE NEW.status='ACTIVE';
          INSERT OR IGNORE INTO memory_v3_pending SELECT NEW.id WHERE NEW.status='ACTIVE' AND NEW.embedding IS NOT NULL;
          INSERT OR IGNORE INTO memory_v3_links SELECT value,NEW.id FROM json_each(NEW.metadata,'$.episode_ids') WHERE type='integer';
        """,
        ),
        (
            "text",
            "UPDATE OF content,status",
            """
          DELETE FROM memory_v3_fts WHERE rowid=OLD.id;
          INSERT INTO memory_v3_fts(rowid,content) SELECT NEW.id,NEW.content WHERE NEW.status='ACTIVE';
        """,
        ),
        (
            "vector",
            "UPDATE OF embedding,status",
            """
          DELETE FROM memory_v3_vectors WHERE id=OLD.id;
          DELETE FROM memory_v3_pending WHERE id=OLD.id;
          INSERT OR IGNORE INTO memory_v3_pending SELECT NEW.id WHERE NEW.status='ACTIVE' AND NEW.embedding IS NOT NULL;
        """,
        ),
        (
            "delete",
            "DELETE",
            """
          DELETE FROM memory_v3_fts WHERE rowid=OLD.id;
          DELETE FROM memory_v3_vectors WHERE id=OLD.id;
          DELETE FROM memory_v3_pending WHERE id=OLD.id;
          DELETE FROM memory_v3_links WHERE summary=OLD.id;
        """,
        ),
        (
            "metadata",
            "UPDATE OF metadata",
            """
          DELETE FROM memory_v3_links WHERE summary=NEW.id;
          INSERT OR IGNORE INTO memory_v3_links SELECT value,NEW.id FROM json_each(NEW.metadata,'$.episode_ids') WHERE type='integer';
        """,
        ),
    ):
        db.execute(
            f"CREATE TRIGGER memory_v3_{name} AFTER {action} ON memories BEGIN {sql} END"
        )
    db.execute("""CREATE TRIGGER memory_v3_invalidate AFTER UPDATE OF content,status,expires_at ON memories
        WHEN OLD.content<>NEW.content OR OLD.status<>NEW.status OR OLD.expires_at IS NOT NEW.expires_at BEGIN
        UPDATE memories SET consolidated_at=NULL WHERE status='ACTIVE' AND memory_type='EVENT' AND id IN (
            SELECT siblings.episode FROM memory_v3_links changed JOIN memory_v3_links siblings USING(summary)
            JOIN memories s ON s.id=changed.summary WHERE changed.episode=NEW.id AND s.status='ACTIVE'
            AND s.source='CONSOLIDATION');
        UPDATE memories SET content='',status='ARCHIVED',embedding=NULL, updated_at=NEW.updated_at
        WHERE status='ACTIVE' AND id IN (SELECT summary FROM memory_v3_links WHERE episode=NEW.id);
        END""")
    db.execute("""CREATE TRIGGER memory_v3_stale_vector AFTER UPDATE OF content ON memories
        WHEN OLD.content<>NEW.content AND OLD.embedding IS NEW.embedding AND NEW.embedding IS NOT NULL
        BEGIN UPDATE memories SET embedding=NULL WHERE id=NEW.id; END""")
    while index_pending(db, 128):
        pass


def index_pending(db, limit):
    rows = db.execute(
        """SELECT p.id,m.embedding FROM memory_v3_pending p
                         JOIN memories m ON m.id=p.id ORDER BY p.id LIMIT ?""",
        (limit,),
    ).fetchall()
    for ident, blob in rows:
        vector = (
            np.frombuffer(blob, dtype=np.float32)
            if blob and len(blob) % 4 == 0
            else None
        )
        index_vector(db, ident, vector)
    return len(rows)


def index_vector(db, ident, vector):
    if vector is not None:
        db.executemany(
            "INSERT OR IGNORE INTO memory_v3_vectors VALUES(?,?,?,?)",
            [
                (len(vector), band, code, ident)
                for band, code in enumerate(buckets(vector))
            ],
        )
    db.execute("DELETE FROM memory_v3_pending WHERE id=?", (ident,))


def lexical_ids(db, text, limit, fiction=False):
    match = expression(text)
    if not match or limit <= 0:
        return []
    scope = ACTIVE if fiction else f"{ACTIVE} AND {NONFICTION}"
    rows = db.execute(
        f"""SELECT f.rowid FROM memory_v3_fts f
        JOIN memories m ON m.id=f.rowid WHERE memory_v3_fts MATCH ? AND {scope}
        ORDER BY rank LIMIT ?""",
        (match, limit),
    )
    return [row[0] for row in rows]


def vector_ids(db, vector, limit, fiction=False, legacy_only=False):
    codes = buckets(vector)
    if not codes or limit <= 0:
        return []
    # Exact and one-bit neighbouring buckets. Bound each posting-list read so
    # repeated/degenerate vectors cannot turn a query into a corpus scan.
    votes = Counter()
    scope = ACTIVE if fiction else f"{ACTIVE} AND {NONFICTION}"
    if legacy_only:
        scope += " AND m.id<0"
    sql = f"""SELECT v.id FROM memory_v3_vectors v JOIN memories m ON m.id=v.id
              WHERE v.dims=? AND v.band=? AND v.bucket=? AND {scope}
              ORDER BY v.id DESC LIMIT ?"""
    for band, code in enumerate(codes):
        for mask in (0, *(1 << i for i in range(BITS))):
            for row in db.execute(sql, (len(vector), band, code ^ mask, limit)):
                votes[row[0]] += 2 if mask == 0 else 1
    return [ident for ident, _ in votes.most_common(limit)]
