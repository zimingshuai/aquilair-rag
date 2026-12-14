"""执行 PostgreSQL 账本数据库的管理操作。

主要 Input：PostgreSQL 配置和应用日志记录器。
主要 Output：确保目标账本数据库存在。
"""

import logging
from contextlib import closing

import psycopg2
from psycopg2 import sql

from base.config import Config
from storage import postgres_schema


# ===========一、数据库初始化==========
def ensure_database_exists(config: Config, app_logger: logging.Logger) -> None:
    """连接默认管理库并确保账本数据库存在。

    Args:
        config: 包含 PostgreSQL 连接字段的项目配置。
        app_logger: 用于记录数据库创建结果的日志记录器。
    Returns:
        None。
    Raises:
        psycopg2.Error: 数据库查询或创建失败时抛出。
    """
    admin_dsn = (
        f"host={config.PG_HOST} port={config.PG_PORT} dbname=postgres "
        f"user={config.PG_USER} password={config.PG_PASSWORD}"
    )
    with closing(psycopg2.connect(admin_dsn)) as connection:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(
                postgres_schema.CHECK_DATABASE_SQL,
                (config.PG_DATABASE,),
            )
            if not cursor.fetchone():
                statement = sql.SQL("CREATE DATABASE {}").format(
                    sql.Identifier(config.PG_DATABASE)
                )
                cursor.execute(statement)
                app_logger.info(
                    "====创建 PostgreSQL 数据库成功==: %s",
                    config.PG_DATABASE,
                )
