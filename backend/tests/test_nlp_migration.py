import sqlite3

from sqlalchemy import create_engine, inspect, text

from app.database.session import _migrate_nlp_v2_quality_fields


def test_nlp_v2_additive_migration_preserves_legacy_rows_and_is_idempotent(tmp_path):
    path = tmp_path / "legacy-nlp.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE nlp_analyses (id TEXT PRIMARY KEY, processing_version TEXT NOT NULL)")
    connection.execute("INSERT INTO nlp_analyses (id, processing_version) VALUES ('legacy-1', 'nlp-v1')")
    connection.commit()
    connection.close()
    engine = create_engine(f"sqlite:///{path}", future=True)

    _migrate_nlp_v2_quality_fields(engine)
    _migrate_nlp_v2_quality_fields(engine)

    columns = {column["name"] for column in inspect(engine).get_columns("nlp_analyses")}
    assert {"extracted_metadata", "technical_concepts", "sections", "entity_review"} <= columns
    with engine.connect() as migrated:
        row = migrated.execute(text("SELECT id, processing_version, extracted_metadata, technical_concepts FROM nlp_analyses WHERE id='legacy-1'")).one()
        assert tuple(row) == ("legacy-1", "nlp-v1", "{}", "[]")
        assert migrated.execute(text("SELECT count(*) FROM schema_migrations WHERE migration_id='nlp_v2_quality_fields'")).scalar_one() == 1
    engine.dispose()
