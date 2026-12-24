"""Index and seed the upstream TAC profiles in the disposable Redis Stack."""

import json
from pathlib import Path
import sys
import time

from redis_om import Migrator, get_redis_connection
from sotopia.database import AgentProfile


def main():
    definitions = json.loads(Path(sys.argv[1]).read_text())
    redis = get_redis_connection()
    version = redis.info("server")["redis_version"]
    modules = {entry["name"]: entry["ver"] for entry in redis.module_list()}
    if version != "7.4.0" or modules != {"search": 21005, "ReJSON": 20803}:
        raise RuntimeError("Unexpected Redis Stack version or modules.")

    Migrator().run()
    verified = []
    for definition in definitions:
        profile = AgentProfile.parse_obj(definition)
        profile.save()
        query = AgentProfile.find(
            (AgentProfile.first_name == profile.first_name) &
            (AgentProfile.last_name == profile.last_name)
        )
        for _ in range(30):
            indexed = query.all()
            if len(indexed) == 1 and indexed[0].pk == profile.pk:
                verified.append(f"{profile.first_name} {profile.last_name}".strip())
                break
            time.sleep(.1)
        else:
            raise RuntimeError(f"Redis profile verification failed for {profile.first_name} {profile.last_name}.")

    print(json.dumps({"version": version, "modules": modules, "profiles": verified,
                      "keys": redis.dbsize()}))


if __name__ == "__main__":
    main()
