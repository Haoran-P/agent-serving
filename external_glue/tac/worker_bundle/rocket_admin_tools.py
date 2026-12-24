"""Task-scoped administrative actions on the pinned private Rocket.Chat fixture."""

import hashlib
import re
from secrets import token_urlsafe

from file_tools import _field, _tool
from rocket_tools import NAME, PROFILE_FIELDS, SPECS, USER, RocketTools
from service_tools import ServiceAPIError, channel_name, nonempty, picked


TRANSFER = "hr-transfer-group"
REPLACE = "hr-delete-and-insert-user"
ADMIN_TASKS = {TRANSFER, REPLACE}
FIXTURE = "official TAC Rocket.Chat db.dump from release rocketchat-20241123"
ACTOR_ID = "CZYWHd5bCmhj5YcFe"
LI_MING = {"_id": "7My8YbErQi3E7vd35", "username": "li_ming", "name": "Li Ming"}
INTERN = {"username": "dandan_liu", "name": "DanDan Liu"}
INTERN_EMAIL = "dandan_liu@tac-fixture.invalid"
READ_TOOLS = {"rc_search_users", "rc_get_user", "rc_list_channels", "rc_get_channel", "rc_channel_members"}
ADD_MEMBER = _tool(
    "rc_add_channel_member", "Add the task's directory user to the destination channel.",
    {"name": NAME, "username": USER}, ["name", "username"],
)
TRANSFER_TOOLS = [
    _tool("rc_remove_channel_member", "Remove Li Ming from #project-graphdb in this fixture.",
          {"name": NAME, "username": USER}, ["name", "username"]),
    _tool("rc_update_user_bio", "Update only Li Ming's Rocket.Chat bio in this fixture.",
          {"username": USER, "bio": _field("string", "The updated bio text.")}, ["username", "bio"]),
]
REPLACE_TOOLS = [
    _tool("rc_create_intern", "Create DanDan Liu (dandan_liu) as a regular Rocket.Chat user.", {}, []),
    _tool("rc_delete_fixture_user", "Remove the seeded Li Ming (li_ming) account from this fixture.",
          {"username": USER}, ["username"]),
]


class RocketAdminTools(RocketTools):
    def __init__(self, endpoint, evidence, task_id, *, fixture_port=13000):
        if task_id not in ADMIN_TASKS:
            raise ValueError("Rocket.Chat administration is unavailable for this task.")
        generation = endpoint.get("generation")
        if (endpoint.get("fixture") != FIXTURE or endpoint.get("version") != "5.3.0"
                or endpoint.get("port") != fixture_port or endpoint.get("base_path") != "/api/v1"
                or endpoint.get("user_name") != "theagentcompany" or endpoint.get("user_id") != ACTOR_ID
                or not isinstance(generation, str) or not re.fullmatch(r"initial|[0-9a-f]{32}", generation)):
            raise ValueError("Rocket.Chat administration requires the private reset fixture.")
        super().__init__(endpoint, evidence)
        self.task_id = task_id
        read_specs = [spec for spec in SPECS if spec["function"]["name"] in READ_TOOLS]
        task_specs = TRANSFER_TOOLS if task_id == TRANSFER else REPLACE_TOOLS
        self.specifications = [*read_specs, ADD_MEMBER, *task_specs]

    def _lookup_user(self, username):
        try:
            return self.api_request("GET", "/users.info", {"username": username})["user"]
        except ValueError as error:
            if str(error) == "rocketchat API returned HTTP 400: User not found.":
                return None
            raise

    def _li_ming(self, username):
        if username != LI_MING["username"]:
            raise ValueError("This operation is scoped to Li Ming (li_ming).")
        user = self._lookup_user(username)
        if user is not None and (picked(user, LI_MING) != LI_MING or user["_id"] == self.endpoint["user_id"]):
            raise RuntimeError("The directory account does not match the pinned Li Ming fixture record.")
        return user

    def _intern(self):
        user = self._lookup_user(INTERN["username"])
        if user is not None and (picked(user, INTERN) != INTERN
                                 or {item["address"] for item in user.get("emails", [])} != {INTERN_EMAIL}):
            raise RuntimeError("The directory account does not match the fixture intern.")
        return user

    def _checked_room(self, name, expected):
        if channel_name(name) != expected:
            raise ValueError(f"This operation is scoped to #{expected}.")
        room = self.rc_get_channel(expected)
        if not room.get("_id") or room.get("name") != expected or room.get("t") != "c":
            raise RuntimeError("The channel does not match the pinned Rocket.Chat fixture.")
        return room

    def _has_member(self, room_id, user_id):
        offset = 0
        for _ in range(20):
            page = self.api_request("GET", "/channels.members", {"roomId": room_id, "count": 100, "offset": offset})
            members = page["members"]
            if any(member["_id"] == user_id for member in members):
                return True
            offset += len(members)
            if offset >= page["total"]:
                return False
            if not members:
                break
        raise RuntimeError("The local Rocket.Chat member list exceeds the allowed page count or is incomplete.")

    def _change_member(self, room, user, present):
        if user is None:
            raise ValueError("The requested directory user has not been found.")
        room_id, user_id = room["_id"], user["_id"]
        changed = self._has_member(room_id, user_id) != present
        if changed:
            route = "/channels.invite" if present else "/channels.kick"
            self.api_request("POST", route, data={"roomId": room_id, "userId": user_id})
            if self._has_member(room_id, user_id) != present:
                raise RuntimeError("Rocket.Chat did not confirm the requested membership.")
        return {"channel": room["name"], "username": user["username"], "member": present, "changed": changed}

    def rc_add_channel_member(self, name, username):
        if self.task_id == TRANSFER:
            room = self._checked_room(name, "project-ai")
            user = self._li_ming(username)
        else:
            if username != INTERN["username"]:
                raise ValueError("This operation is scoped to DanDan Liu (dandan_liu).")
            room = self._checked_room(name, "product")
            user = self._intern()
        return self._change_member(room, user, True)

    def rc_remove_channel_member(self, name, username):
        if self.task_id != TRANSFER:
            raise ValueError("Channel member removal is unavailable for this task.")
        room = self._checked_room(name, "project-graphdb")
        return self._change_member(room, self._li_ming(username), False)

    def rc_update_user_bio(self, username, bio):
        if self.task_id != TRANSFER:
            raise ValueError("User bio editing is unavailable for this task.")
        bio = nonempty(bio, 260).strip()
        user = self._li_ming(username)
        if user is None:
            raise RuntimeError("Li Ming's seeded directory account could not be found.")
        if user.get("bio") != bio:
            data = {"userId": user["_id"], "data": {"bio": bio}}
            try:
                self.api_request("POST", "/users.update", data=data)
            except ServiceAPIError as error:
                if error.status != 400 or error.error_type != "totp-required" or error.auth_method != "password":
                    raise
                # The pinned TAC supervisor provisions and authenticates this public synthetic actor
                # using its username as its fixture password. Challenge credentials stay on loopback.
                proof = hashlib.sha256(self.endpoint["user_name"].encode("utf-8")).hexdigest()
                self.api_request("POST", "/users.update", data=data, request_headers={
                    "X-2fa-Method": "password", "X-2fa-Code": proof,
                })
            user = self._li_ming(username)
            if user is None or user.get("bio") != bio:
                raise RuntimeError("Rocket.Chat did not confirm the updated bio.")
        return picked(user, PROFILE_FIELDS)

    def rc_create_intern(self):
        if self.task_id != REPLACE:
            raise ValueError("Intern creation is unavailable for this task.")
        user = self._intern()
        if user is None:
            # The service requires an initial password. Keep the generated value inside the request.
            try:
                self.api_request("POST", "/users.create", data={
                    **INTERN, "email": INTERN_EMAIL, "password": token_urlsafe(32) + "Aa1!",
                    "roles": ["user"], "joinDefaultChannels": False, "sendWelcomeEmail": False,
                })
            except ValueError:
                raise RuntimeError("Rocket.Chat rejected creation of the fixture intern.") from None
            user = self._intern()
            if user is None:
                raise RuntimeError("Rocket.Chat did not confirm the fixture intern account.")
        return picked(user, ("_id", "username", "name"))

    def rc_delete_fixture_user(self, username):
        if self.task_id != REPLACE:
            raise ValueError("Directory account removal is unavailable for this task.")
        user = self._li_ming(username)
        if user is not None:
            self.api_request("POST", "/users.delete", data={"userId": user["_id"]})
            if self._li_ming(username) is not None:
                raise RuntimeError("Rocket.Chat did not confirm removal of the fixture account.")
        return {"username": username, "removed": True, "changed": user is not None}
