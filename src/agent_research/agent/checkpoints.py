from collections.abc import Iterator, Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import WRITES_IDX_MAP, BaseCheckpointSaver, ChannelVersions, Checkpoint
from langgraph.checkpoint.base import CheckpointMetadata, CheckpointTuple, get_checkpoint_metadata
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agent_research.db.models.recovery import CheckpointRow, CheckpointWriteRow
from agent_research.observability.runtime import observer
from agent_research.reliability.journal import ExecutionJournal, RunClaim


class PostgresProgress(BaseCheckpointSaver[int]):
    """Synchronous LangGraph saver bound to one owned PostgreSQL execution."""

    def __init__(self, journal: ExecutionJournal, claim: RunClaim):
        super().__init__()
        self.journal = journal
        self.claim = claim

    def _scope(self, config: RunnableConfig) -> tuple[str, str | None]:
        fields = config.get("configurable") or {}
        if fields.get("thread_id") != str(self.claim.execution_id):
            raise ValueError("Checkpoint thread does not match the active execution")
        return fields.get("checkpoint_ns", ""), fields.get("checkpoint_id")

    def _config(self, namespace: str, checkpoint_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": str(self.claim.execution_id), "checkpoint_ns": namespace,
                                 "checkpoint_id": checkpoint_id}}

    def _tuple(self, session: Session, row: CheckpointRow) -> CheckpointTuple:
        writes = session.scalars(select(CheckpointWriteRow).where(
            CheckpointWriteRow.run_id == row.run_id, CheckpointWriteRow.namespace == row.namespace,
            CheckpointWriteRow.checkpoint_id == row.checkpoint_id,
        ).order_by(CheckpointWriteRow.task_path, CheckpointWriteRow.task_id, CheckpointWriteRow.position))
        return CheckpointTuple(
            config=self._config(row.namespace, row.checkpoint_id),
            checkpoint=cast(Checkpoint, self.serde.loads_typed((row.encoding, row.payload))),
            metadata=cast(CheckpointMetadata, row.details),
            parent_config=self._config(row.namespace, row.parent_id) if row.parent_id is not None else None,
            pending_writes=[(write.task_id, write.channel, self.serde.loads_typed((write.encoding, write.payload)))
                            for write in writes],
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return next(self.list(config, limit=1), None)

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None, limit: int | None = None) -> Iterator[CheckpointTuple]:
        statement = select(CheckpointRow).where(CheckpointRow.run_id == self.claim.execution_id)
        if config is not None:
            namespace, checkpoint_id = self._scope(config)
            statement = statement.where(CheckpointRow.namespace == namespace)
            if checkpoint_id is not None:
                statement = statement.where(CheckpointRow.checkpoint_id == checkpoint_id)
        if before is not None:
            _, checkpoint_id = self._scope(before)
            if checkpoint_id is not None:
                statement = statement.where(CheckpointRow.checkpoint_id < checkpoint_id)
        if filter is not None:
            statement = statement.where(CheckpointRow.details.contains(filter))
        with observer().span("db.checkpoint.read"), self.journal.store.sessions.begin() as session:
            self.journal.checkpoint_access(session, self.claim)
            results = [self._tuple(session, row) for row in session.scalars(
                statement.order_by(CheckpointRow.checkpoint_id.desc()).limit(limit)
            )]
        yield from results

    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        namespace, parent = self._scope(config)
        encoding, payload = self.serde.dumps_typed(checkpoint)
        with observer().span("db.checkpoint.write"), self.journal.store.sessions.begin() as session:
            self.journal.checkpoint_access(session, self.claim)
            session.execute(insert(CheckpointRow).values(
                run_id=self.claim.execution_id, namespace=namespace, checkpoint_id=checkpoint["id"],
                parent_id=parent, encoding=encoding, payload=payload, details=get_checkpoint_metadata(config, metadata),
            ).on_conflict_do_nothing())
        return self._config(namespace, checkpoint["id"])

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str,
                   task_path: str = "") -> None:
        namespace, checkpoint_id = self._scope(config)
        if checkpoint_id is None:
            raise ValueError("Pending writes require a checkpoint ID")
        with observer().span("db.checkpoint.write"), self.journal.store.sessions.begin() as session:
            self.journal.checkpoint_access(session, self.claim)
            for index, (channel, value) in enumerate(writes):
                position = WRITES_IDX_MAP.get(channel, index)
                encoding, payload = self.serde.dumps_typed(value)
                statement = insert(CheckpointWriteRow).values(
                    run_id=self.claim.execution_id, namespace=namespace, checkpoint_id=checkpoint_id,
                    task_id=task_id, position=position, task_path=task_path, channel=channel,
                    encoding=encoding, payload=payload,
                )
                if position < 0:
                    statement = statement.on_conflict_do_update(
                        index_elements=["run_id", "namespace", "checkpoint_id", "task_id", "position"],
                        set_={"encoding": encoding, "payload": payload},
                    )
                else:
                    statement = statement.on_conflict_do_nothing()
                session.execute(statement)
