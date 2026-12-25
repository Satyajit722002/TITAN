"""Opt-in history for analyzed inference responses (PostgreSQL default, SQLite path-mode)."""
import csv
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from configs.inference_config import InferenceConfig
from src.inference.prediction_analysis import PredictionAnalyzer


class PredictionHistory:
    """Persist and query analyzed predictions.

    Backend selection is explicit with NO silent fallback or dual writes:
    - Passing ``repository`` or ``session_factory`` uses PostgreSQL via SQLAlchemy.
    - Passing ``path`` (explicit filesystem path) uses that SQLite database file
      for offline tests or legacy inspection.
    - Calling ``PredictionHistory()`` with no arguments uses PostgreSQL via the
      restricted ``titan_app`` role configured in the project root ``.env``.
    """

    def __init__(self, path=None, *, repository=None, session_factory=None):
        if repository is not None and path is not None:
            raise ValueError('Specify either a SQLite path or a PostgreSQL repository, not both')
        if session_factory is not None and path is not None:
            raise ValueError('Specify either a SQLite path or a session_factory, not both')

        if repository is not None:
            self.backend = 'postgres'
            self.path = None
            self.repository = repository
            return

        if session_factory is not None:
            from src.database.repositories.prediction_repository import PredictionRepository

            self.backend = 'postgres'
            self.path = None
            self.repository = PredictionRepository(session_factory)
            return

        if path is not None:
            self.backend = 'sqlite'
            self.path = Path(path)
            self.repository = None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS predictions (seq INTEGER PRIMARY KEY, prediction_id TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL, model_name TEXT NOT NULL, experiment_id TEXT NOT NULL, payload TEXT NOT NULL)')
                db.execute('CREATE INDEX IF NOT EXISTS prediction_model_idx ON predictions(model_name, seq)')
            return

        # Default runtime backend: PostgreSQL with restricted titan_app role.
        from src.database.repositories.prediction_repository import PredictionRepository
        from src.database.session import create_session_factory

        self.backend = 'postgres'
        self.path = None
        self.repository = PredictionRepository(create_session_factory(role='app'))

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def _record(self, config, analyzer, prediction, checkpoint, batch=None):
        if analyzer.config != config:
            raise ValueError('Analyzer configuration mismatch')
        if prediction.get('model_name') != config.model_name or prediction.get('experiment_id') != config.experiment_id:
            raise ValueError('Prediction provenance mismatch')
        if not isinstance(checkpoint, dict) or not checkpoint:
            raise ValueError('Missing checkpoint metadata')
        result = analyzer.analyze(prediction)
        latency = result.get('forward_latency_ms') if batch is None else batch.get('forward_latency_ms')
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            raise ValueError('Invalid forward latency')
        # Explicit allowlist: never persist image bytes or source paths from image metadata.
        image = result.get('image', {})
        record = {k: result[k] for k in ('model_name','experiment_id','predicted_class_index','predicted_class_name','superclass','confidence','top_k','prediction_margin','entropy','normalized_entropy','confidence_category','probabilities')}
        record.update(schema_version=1, prediction_id=str(uuid4()), created_at=datetime.now(timezone.utc).isoformat(), device=config.device, precision=config.precision, checkpoint=config.checkpoint, checkpoint_metadata=checkpoint, image={k:image[k] for k in ('format','original_width','original_height','encoded_bytes','image_size') if k in image}, forward_latency_ms=latency, latency_scope='image' if batch is None else 'batch')
        if batch is not None:
            record.update(sample_index=result['sample_index'], batch_index=result['batch_index'], batch_samples=batch['samples'])
        return record

    def _insert(self, records):
        if self.backend == 'postgres':
            return self.repository.create_batch(records)
        rows = [(r['prediction_id'],r['created_at'],r['model_name'],r['experiment_id'],json.dumps(r,allow_nan=False)) for r in records]
        with closing(self._connect()) as db, db:
            db.executemany('INSERT INTO predictions(prediction_id,created_at,model_name,experiment_id,payload) VALUES (?,?,?,?,?)', rows)
        return [json.loads(row[-1]) for row in rows]

    def save(self, config: InferenceConfig, analyzer: PredictionAnalyzer, prediction):
        return self._insert([self._record(config,analyzer,prediction,prediction.get('checkpoint_metadata'))])[0]

    def save_batch(self, config, analyzer, response):
        predictions = response['predictions']
        batches = response['batches']
        if not predictions or response['samples'] != len(predictions):
            raise ValueError('Invalid batch sample count')
        records = []
        cursor = 0
        for i,b in enumerate(batches):
            n = b['samples']
            if b['batch_index'] != i or type(n) is not int or not 1 <= n <= config.batch_size:
                raise ValueError('Invalid batch metadata')
            for p in predictions[cursor:cursor+n]:
                if p['sample_index'] != cursor or p['batch_index'] != i:
                    raise ValueError('Invalid sample order')
                records.append(self._record(config,analyzer,p,response['checkpoint_metadata'],b))
                cursor += 1
        if cursor != len(predictions) or sum(b['samples'] for b in batches) != cursor:
            raise ValueError('Batch coverage mismatch')
        return self._insert(records)

    def get(self, prediction_id):
        if self.backend == 'postgres':
            return self.repository.get_by_id(prediction_id)
        with closing(self._connect()) as db:
            row = db.execute('SELECT payload FROM predictions WHERE prediction_id=?',(prediction_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def count(self, *, model_name=None, experiment_id=None, start_time=None, end_time=None, latency_scope=None, confidence_category=None):
        if self.backend == 'postgres':
            return self.repository.count(
                model_name=model_name,
                experiment_id=experiment_id,
                start_time=start_time,
                end_time=end_time,
                latency_scope=latency_scope,
                confidence_category=confidence_category,
            )
        records = self.list_predictions(
            model_name=model_name,
            experiment_id=experiment_id,
            start_time=start_time,
            end_time=end_time,
            latency_scope=latency_scope,
            confidence_category=confidence_category,
            limit=1000,
            offset=0,
        )
        return len(records)

    def list_predictions(
        self,
        *,
        model_name=None,
        experiment_id=None,
        start_time=None,
        end_time=None,
        latency_scope=None,
        confidence_category=None,
        limit=100,
        offset=0,
    ):
        if type(limit) is not int or not 1 <= limit <= 1000 or type(offset) is not int or offset < 0:
            raise ValueError('Invalid pagination')
        if self.backend == 'postgres':
            return self.repository.list_predictions(
                model_name=model_name,
                experiment_id=experiment_id,
                start_time=start_time,
                end_time=end_time,
                latency_scope=latency_scope,
                confidence_category=confidence_category,
                limit=limit,
                offset=offset,
            )
        clauses = []
        args = []
        if model_name is not None:
            clauses.append('model_name=?')
            args.append(model_name)
        if experiment_id is not None:
            clauses.append('experiment_id=?')
            args.append(experiment_id)
        if start_time is not None:
            s_val = start_time.isoformat() if isinstance(start_time, datetime) else str(start_time)
            clauses.append('created_at>=?')
            args.append(s_val)
        if end_time is not None:
            e_val = end_time.isoformat() if isinstance(end_time, datetime) else str(end_time)
            clauses.append('created_at<=?')
            args.append(e_val)
        query = 'SELECT payload FROM predictions'
        if clauses:
            query += ' WHERE ' + ' AND '.join(clauses)
        with closing(self._connect()) as db:
            rows = db.execute(query + ' ORDER BY seq DESC LIMIT ? OFFSET ?', (*args, limit, offset)).fetchall()
        records = [json.loads(r[0]) for r in rows]
        if latency_scope is not None:
            records = [r for r in records if r.get('latency_scope') == latency_scope]
        if confidence_category is not None:
            records = [r for r in records if r.get('confidence_category') == confidence_category]
        return records

    def export(self, destination, *, model_name=None, experiment_id=None, start_time=None, end_time=None, limit=1000, offset=0):
        path = Path(destination)
        if path.suffix.lower() not in ('.json','.csv'):
            raise ValueError('Expected JSON or CSV destination')
        records = self.list_predictions(
            model_name=model_name,
            experiment_id=experiment_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )
        # Exclusive creation avoids overwriting existing files or the database.
        with path.open('x',encoding='utf-8',newline='') as handle:
            if path.suffix.lower()=='.json':
                json.dump(records,handle,indent=2,allow_nan=False)
            else:
                fields = ['prediction_id','created_at','model_name','experiment_id','device','predicted_class_name','superclass','confidence','confidence_category','forward_latency_ms','latency_scope']
                writer = csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
                writer.writeheader()
                writer.writerows(records)
        return len(records)
