"""Typed directory, channel and message operations on the official local chat."""

from datetime import datetime, timezone
import hashlib
import time

from file_tools import _field, _tool
from service_tools import ServiceAPIError, ServiceTools, TEXT, channel_name, nonempty, picked


COUNT = _field("integer", "Maximum number of records to read, between 1 and 100.")
NAME = _field("string", "Public channel name, optionally prefixed with #.")
USER = _field("string", "Username from the local Rocket.Chat directory.")
WAIT = _field("integer", "Maximum seconds to wait for a reply, between 1 and 600.")
ROLE = {"type": "string", "enum": ["owner", "moderator", "leader"]}
PROFILE_FIELDS = ("_id", "username", "name", "bio", "nickname", "statusText", "customFields")
CHANNEL_FIELDS = ("_id", "name", "fname", "description", "topic", "usersCount", "u", "t")
MESSAGE_FIELDS = ("_id", "rid", "msg", "ts", "u", "t", "tmid")
SPECS = [
    _tool("rc_search_users", "Search the local Rocket.Chat directory by name or username.",
          {"search": TEXT}, []),
    _tool("rc_get_user", "Read the local Rocket.Chat directory profile for one user.",
          {"username": USER}, ["username"]),
    _tool("rc_list_channels", "List public channels in the local Rocket.Chat directory.",
          {"search": TEXT}, []),
    _tool("rc_get_channel", "Read a public Rocket.Chat channel's details and page path.",
          {"name": NAME}, ["name"]),
    _tool("rc_channel_history", "Read recent messages from a public Rocket.Chat channel.",
          {"name": NAME, "count": COUNT}, ["name"]),
    _tool("rc_channel_members", "List members of a public Rocket.Chat channel.",
          {"name": NAME}, ["name"]),
    _tool("rc_create_channel", "Create a public channel in the local Rocket.Chat instance.",
          {"name": NAME}, ["name"]),
    _tool("rc_join_channel", "Join a public local Rocket.Chat channel.",
          {"name": NAME}, ["name"]),
    _tool("rc_add_channel_member", "Add a directory user to a public Rocket.Chat channel.",
          {"name": NAME, "username": USER}, ["name", "username"]),
    _tool("rc_grant_channel_role", "Assign a channel-scoped role to a Rocket.Chat member.",
          {"name": NAME, "username": USER, "role": ROLE}, ["name", "username", "role"]),
    _tool("rc_post_channel_message", "Post a supplied text message to a public local channel.",
          {"name": NAME, "message": TEXT}, ["name", "message"]),
    _tool("rc_direct_history", "Read recent messages from the current actor's local one-to-one chat.",
          {"username": USER, "count": COUNT}, ["username"]),
    _tool("rc_send_direct_message", "Send a supplied text message to one local directory user.",
          {"username": USER, "message": TEXT}, ["username", "message"]),
    _tool("rc_wait_for_direct_reply", "Return the oldest undelivered reply from this task, waiting if none is available.",
          {"username": USER, "seconds": WAIT}, ["username", "seconds"]),
]


def record_limit(count):
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 100:
        raise ValueError("Use a record count between 1 and 100.")
    return count


class RocketTools(ServiceTools):
    def __init__(self, endpoint, evidence):
        super().__init__("rocketchat", endpoint, evidence)
        self.specifications = SPECS
        self._task_started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self._rooms = {}
        self._reply_cursor = {}
        self._returned_replies = set()
        self._det_msg_seq = 0

    def _next_det_msg_id(self, room_id, text):
        self._det_msg_seq += 1
        digest = hashlib.sha256(
            f"tac-rc-msg:{self._det_msg_seq}:{room_id}:{text}".encode("utf-8")
        ).hexdigest()
        return f"tacm{digest[:20]}"

    def directory(self, route, collection):
        offset = 0
        while offset < 2000:
            response = self.api_request("GET", route, {"count": 100, "offset": offset})
            records = response[collection]
            yield from records
            offset += len(records)
            if not records or offset >= response.get("total", offset):
                return
        raise RuntimeError("The local Rocket.Chat directory exceeds the allowed record limit.")

    def rc_search_users(self, search=""):
        term = nonempty(search).casefold() if search else ""
        matches = []
        for user in self.directory("/users.list", "users"):
            names = " ".join(str(user.get(field, "")) for field in ("username", "name", "nickname"))
            if term in names.casefold():
                matches.append(picked(user, PROFILE_FIELDS))
        return matches[:100]

    def rc_get_user(self, username):
        result = self.api_request("GET", "/users.info", {"username": channel_name(username)})
        return picked(result["user"], PROFILE_FIELDS)

    def rc_list_channels(self, search=""):
        term = nonempty(search).lstrip("#").casefold() if search else ""
        matches = []
        for channel in self.directory("/channels.list", "channels"):
            name = channel.get("name", "")
            if term in name.casefold():
                matches.append({**picked(channel, CHANNEL_FIELDS), "browser_url": f"{self.origin}/channel/{name}"})
        return matches[:100]

    def rc_get_channel(self, name):
        name = channel_name(name)
        result = self.api_request("GET", "/channels.info", {"roomName": name})
        channel = result["channel"]
        return {**picked(channel, CHANNEL_FIELDS), "browser_url": f"{self.origin}/channel/{name}"}

    def rc_channel_history(self, name, count=30):
        room = self.rc_get_channel(name)
        result = self.api_request("GET", "/channels.history", {"roomId": room["_id"], "count": record_limit(count)})
        return [picked(message, MESSAGE_FIELDS) for message in result["messages"]]

    def rc_channel_members(self, name):
        room = self.rc_get_channel(name)
        route = "/channels.members"
        params = {"roomId": room["_id"], "count": 100}
        result = self.api_request("GET", route, params)
        return [picked(user, PROFILE_FIELDS) for user in result["members"]]

    def rc_create_channel(self, name):
        name = channel_name(name)
        result = self.api_request("POST", "/channels.create", data={"name": name})
        return {**picked(result["channel"], CHANNEL_FIELDS), "browser_url": f"{self.origin}/channel/{name}"}

    def rc_join_channel(self, name):
        room = self.rc_get_channel(name)
        result = self.api_request("POST", "/channels.join", data={"roomId": room["_id"]})
        return {"channel": picked(result["channel"], CHANNEL_FIELDS)}

    def rc_add_channel_member(self, name, username):
        room = self.rc_get_channel(name)
        user = self.rc_get_user(username)
        result = self.api_request("POST", "/channels.invite", data={"roomId": room["_id"], "userId": user["_id"]})
        return {"channel": room["name"], "username": user["username"], "success": result["success"]}

    def rc_grant_channel_role(self, name, username, role):
        route = {"owner": "/channels.addOwner", "moderator": "/channels.addModerator",
                 "leader": "/channels.addLeader"}.get(role)
        if route is None:
            raise ValueError("Choose owner, moderator, or leader.")
        room = self.rc_get_channel(name)
        user = self.rc_get_user(username)
        result = self.api_request("POST", route, data={"roomId": room["_id"], "userId": user["_id"]})
        return {"channel": room["name"], "username": user["username"], "role": role,
                "success": result["success"]}

    def rc_post_channel_message(self, name, message):
        room = self.rc_get_channel(name)
        return self.post_message(room["_id"], message)

    def post_message(self, room_id, message):
        text = nonempty(message, 5000)
        payload = {"_id": self._next_det_msg_id(room_id, text), "rid": room_id, "msg": text}
        result = self.api_request("POST", "/chat.sendMessage", data={"message": payload})
        return picked(result["message"], MESSAGE_FIELDS)

    def rc_direct_history(self, username, count=30):
        user = self.rc_get_user(username)
        return [picked(message, MESSAGE_FIELDS) for message in self.direct_messages(user["_id"], count)]

    def direct_messages(self, user_id, count, **filters):
        # In 5.3 im.history also accepts the peer's user ID for pre-existing conversations.
        room_id = self._rooms.get(user_id, user_id)
        try:
            result = self.api_request("GET", "/im.history",
                                      {"roomId": room_id, "count": record_limit(count), **filters})
        except ServiceAPIError as error:
            if user_id not in self._rooms and str(error) == "rocketchat API returned HTTP 403: unauthorized":
                return []
            raise
        return result.get("messages") or []

    def rc_send_direct_message(self, username, message):
        text = nonempty(message, 5000)
        user = self.rc_get_user(username)
        result = self.api_request("POST", "/im.create", data={"username": user["username"]})
        room_id = result["room"]["rid"]
        self._rooms[user["_id"]] = room_id
        payload = {"_id": self._next_det_msg_id(room_id, text), "rid": room_id, "msg": text}
        # Rocket.Chat 5.3 may return error-not-allowed before a new DM subscription is visible.
        # Retry only an explicit rejection; keep the same server-enforced unique message ID.
        for delay in (0, 0.25, 0.5, 1, 2, 4):
            if delay:
                time.sleep(delay)
            try:
                sent = self.api_request("POST", "/chat.sendMessage", data={"message": payload})["message"]
            except ServiceAPIError as error:
                denied = (error.error_type == "error-not-allowed" or
                          str(error) == "rocketchat API returned HTTP 400: error-not-allowed")
                if error.status == 400 and denied and delay < 4:
                    continue
                raise
            if (sent.get("_id"), sent.get("rid"), sent.get("u", {}).get("_id")) != (
                    payload["_id"], room_id, self.endpoint["user_id"]):
                raise RuntimeError("Rocket.Chat did not confirm delivery to the selected DM room.")
            return picked(sent, MESSAGE_FIELDS)

    def _next_reply(self, user_id):
        since = self._reply_cursor.get(user_id, self._task_started)
        replies = []
        offset = 0
        while True:
            batch = self.direct_messages(user_id, 100, oldest=since, inclusive="true", offset=offset)
            replies.extend(message for message in batch
                           if message.get("u", {}).get("_id") == user_id
                           and message.get("_id") not in self._returned_replies)
            if len(batch) < 100:
                break
            offset += len(batch)
        if replies:
            reply = min(replies, key=lambda message: (message["ts"], message["_id"]))
            self._reply_cursor[user_id] = reply["ts"]
            self._returned_replies.add(reply["_id"])
            return picked(reply, MESSAGE_FIELDS)
        return None

    def rc_wait_for_direct_reply(self, username, seconds):
        if not isinstance(seconds, int) or isinstance(seconds, bool) or not 1 <= seconds <= 600:
            raise ValueError("Wait for between 1 and 600 seconds.")
        user = self.rc_get_user(username)
        start = time.monotonic()
        while True:
            reply = self._next_reply(user["_id"])
            elapsed = time.monotonic() - start
            if reply is not None or elapsed >= seconds:
                return {"reply": reply, "elapsed_seconds": elapsed}
            time.sleep(min(2, seconds - elapsed))
