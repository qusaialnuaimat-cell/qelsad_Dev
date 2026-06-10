"""
QlSAD Base Service
====================
All QlSAD services inherit from ``BaseService``.

Provides:
  - Shared async database session
  - Structured logger pre-bound with service name
  - Standard CRUD helpers (create, get_by_id, list, update, delete)
  - Settings access

Usage::

    from backend.services.base import BaseService
    from backend.models.well import Well

    class WellService(BaseService[Well]):
        model = Well

        async def get_by_uwi(self, uwi: str) -> Well | None:
            result = await self._session.execute(
                select(Well).where(Well.uwi == uwi)
            )
            return result.scalar_one_or_none()
"""

from __future__ import annotations

import uuid
from typing import Any, Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config.settings import Settings, get_settings
from backend.core.exceptions import RecordNotFoundError
from backend.core.logging import get_logger
from backend.db.base import Base

# Generic type variable for the ORM model
ModelT = TypeVar("ModelT", bound=Base)


class BaseService(Generic[ModelT]):
    """
    Generic async service providing standard CRUD operations.

    Args:
        session:  An injected ``AsyncSession`` from the FastAPI dependency.
        model:    The SQLAlchemy ORM class this service operates on.
                  Override ``model`` as a class attribute in subclasses.
    """

    #: Subclasses set this to their ORM model class
    model: type[ModelT]

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._settings: Settings = get_settings()
        self._logger = get_logger(
            f"{self.__class__.__module__}.{self.__class__.__name__}"
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_by_id(self, record_id: uuid.UUID | int) -> ModelT:
        """
        Fetch a single record by primary key.

        Raises:
            RecordNotFoundError: if no record exists with the given id.
        """
        record = await self._session.get(self.model, record_id)
        if record is None:
            raise RecordNotFoundError(
                self.model.__tablename__,
                identifier=record_id,
            )
        return record

    async def list_all(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ModelT]:
        """Return a paginated list of records ordered by primary key."""
        stmt = select(self.model).limit(limit).offset(offset)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def create(self, **kwargs: Any) -> ModelT:
        """
        Instantiate and persist a new record.

        Args:
            **kwargs: Column values passed directly to the model constructor.

        Returns:
            The newly created and refreshed ORM instance.
        """
        instance = self.model(**kwargs)
        self._session.add(instance)
        await self._session.flush()      # get DB-assigned id before commit
        await self._session.refresh(instance)
        self._logger.info(
            "record_created",
            table=self.model.__tablename__,
            id=str(getattr(instance, "id", None)),
        )
        return instance

    async def update(
        self,
        record_id: uuid.UUID | int,
        **kwargs: Any,
    ) -> ModelT:
        """
        Update a record's fields by primary key.

        Args:
            record_id: Primary key of the record to update.
            **kwargs:  Column names and their new values.

        Returns:
            The updated ORM instance.

        Raises:
            RecordNotFoundError: if the record does not exist.
        """
        instance = await self.get_by_id(record_id)
        for field, value in kwargs.items():
            setattr(instance, field, value)
        await self._session.flush()
        await self._session.refresh(instance)
        self._logger.info(
            "record_updated",
            table=self.model.__tablename__,
            id=str(record_id),
            fields=list(kwargs.keys()),
        )
        return instance

    async def delete(self, record_id: uuid.UUID | int) -> None:
        """
        Delete a record by primary key.

        Raises:
            RecordNotFoundError: if the record does not exist.
        """
        instance = await self.get_by_id(record_id)
        await self._session.delete(instance)
        self._logger.info(
            "record_deleted",
            table=self.model.__tablename__,
            id=str(record_id),
        )

    async def count(self) -> int:
        """Return total record count for the model's table."""
        from sqlalchemy import func
        result = await self._session.execute(
            select(func.count()).select_from(self.model)
        )
        return result.scalar_one()
