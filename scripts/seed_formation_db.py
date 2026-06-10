#!/usr/bin/env python3
"""Seed the QlSAD database with Libyan formation reference data."""
import sys, asyncio
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

from backend.core.logging import configure_logging, get_logger
configure_logging()
logger = get_logger(__name__)

async def seed():
    from backend.db.session import async_session_factory
    from backend.services.geology.formations import FormationDatabase
    from backend.cache.redis_client import get_redis
    from backend.cache.cache_manager import CacheTTL

    db = FormationDatabase()
    formations = db.to_dict_list()
    logger.info("seeding_formations", count=len(formations))

    try:
        redis = await get_redis()
        await redis.set_json("formations", "all", formations, ttl=CacheTTL.FORMATION_DB)
        await redis.set_json("formations", "sirte", db.to_dict_list("SIRTE"), ttl=CacheTTL.FORMATION_DB)
        await redis.set_json("formations", "murzuq", db.to_dict_list("MURZUQ"), ttl=CacheTTL.FORMATION_DB)
        await redis.set_json("formations", "ghadames", db.to_dict_list("GHADAMES"), ttl=CacheTTL.FORMATION_DB)
        logger.info("formation_cache_seeded")
    except Exception as e:
        logger.warning("redis_seed_failed", error=str(e))

    print(f"✅ Seeded {len(formations)} Libyan formations into cache.")

if __name__ == "__main__":
    asyncio.run(seed())
