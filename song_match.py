"""Name matching: what a player reports (artist / title / duration) -> a song pack, when no exact key knows it.

ONE rule set, mirrored line for line in ShaderEditor `beat/SongIndex.java` (match / cleanTitle / norm); keep both in
step and keep both test suites green (test_song_match.py here, SongIndexMatchTest.java there). SONG_INPUT_SPEC.md A.7.

Tiers, first hit wins:
  1. exact key (yt:<id> / file: / meta:)                 -- no duration check
  2. RAW names: norm(title), norm(artist + title)        -- the phone's v146 rule, unchanged
  3. CLEAN names: the same after clean_title() strips non-recording extras ("(Official Video)", "[4K Remaster]",
     "feat. X", "[videoId]", "Artist - " prefixes, "(from the series ...)")

Index side, each pack is named by its title, artist + title, its file-name stem and the stem after "Artist - ";
in the CLEAN tier by the same names run through clean_title().

Duration (tiers 2-3): a candidate whose pack duration differs from the player's by more than max(2 s, 10 %) is
skipped, when both are known.

Artist (2026-12-04): the reported artist (+ an "Artist - " prefix in the title) picks the candidates it agrees
with (normalised; any listed artist overlapping counts, credits split on feat. / & / , ...). When the player
REPORTED an artist and no candidate agrees, only candidates that name no artist stay; none -> no match
("Brass Against - Aerials" never becomes the System Of A Down pack, a cover is not the original). A pack named
only by its file (artist = the file's folder, title = the file name) names no artist through that folder: a folder
like "Music" or "AI Music Videos" is no credit (folder_named); an "Artist - " prefix in its file name still is.

Pick (2026-12-04): among the candidates left, the closest duration (both known), then index order.

Ambiguous = the winning tier saw more than one distinct pack that passed. The first one is still returned (phone
parity), but `confident` is False, so the desktop never aliases it into track_keys. Confident also needs some
corroboration: the player's duration was checked, or the reported artist shows up in the pack's names.

Recording-changing words are never stripped (Instrumental, Live, Acoustic, Remix, slowed/reverb, sped up,
Rerecorded / Taylor's Version, Demo, Cover, ...): "Oslo (Instrumental)" stays "oslo instrumental" and does not
meet the vocal pack "Oslo".
"""

import re
import unicodedata
from urllib.parse import unquote

DURATION_TOL_S = 2.0
DURATION_TOL_FRAC = 0.10

_NORM_CATS = {"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No"}

# Words that make it a different recording: a group / tail containing one is never stripped.
KEEP = re.compile(r"\b(?:instrumental|inst|live|acoustic|unplugged|remix|rmx|mix|slowed|reverb|sped|nightcore"
                  r"|re-?recorded|taylor'?s version|demo|cover|karaoke|acapella|a cappella|session|sessions"
                  r"|extended|reprise|orchestral|piano version|chopped|screwed|8d|bass boosted)\b")
# A whole bracket group / " - " tail that is only packaging, not the recording.
EXTRA = re.compile(r"^(?:official\b.*"
                   r"|(?:music |lyrics? |animated |visuali[sz]er |hd |hq |4k |audio )*"
                   r"(?:video|audio|visuali[sz]er|lyrics?)"
                   r"|lyrics?|hd|hq|4k|explicit|clean|audio only|color coded lyrics"
                   r"|(?:4k |hd )?(?:\d{4} )?(?:digital(?:ly)? )?remaster(?:ed)?(?: version)?(?: \d{4})?(?: 4k| hd)?"
                   r"|(?:single|album|radio|original) version"
                   r"|(?:feat|ft|featuring|with)\b.*|prod\b.*|from\b.*)$")
_GROUP = re.compile(r"[(\[]([^()\[\]]*)[)\]]")
_VIDEO_ID = re.compile(r"\s*\[[a-z0-9_-]{11}\]\s*$")
_FEAT = re.compile(r"\s(?:feat\.?|ft\.?|featuring)\s[^()\[\]]*")
_DASH = re.compile(r"\s[-–—]\s")
_TAIL = re.compile(r"\s(?:official\s(?:music\s)?(?:video|audio|lyric video|visuali[sz]er)|lyric video|lyrics"
                   r"|official)\s*$")
_SPACES = re.compile(r"\s+")


def norm(s):
    """Lowercase, letters + numbers only (SongIndex.norm)."""
    return "".join(c for c in (s or "").lower() if unicodedata.category(c) in _NORM_CATS)


def _strip_groups(s):
    """Drop packaging bracket groups, keep recording-changing ones (and unknown ones)."""
    def rep(m):
        inner = m.group(1).strip()
        if KEEP.search(inner):
            return " " + inner + " "
        if EXTRA.match(inner):
            return " "
        return " " + inner + " "
    return _GROUP.sub(rep, s)


def _dash_outside(s):
    """Index span of the first " - " (or en/em dash) that is not inside brackets, or None."""
    for m in _DASH.finditer(s):
        depth = 0
        for c in s[:m.start()]:
            if c in "([":
                depth += 1
            elif c in ")]" and depth > 0:
                depth -= 1
        if depth == 0:
            return m.start(), m.end()
    return None


def _bare(s):
    return _SPACES.sub(" ", _GROUP.sub(" ", s)).strip()


def clean_title(title):
    """A title without non-recording extras, lowercased (feed it to norm()). Same as SongIndex.cleanTitle."""
    s = (title or "").lower()
    s = _VIDEO_ID.sub("", s)
    d = _dash_outside(s)
    if d is not None:
        left, rest = s[:d[0]].strip(), s[d[1]:].strip()
        rest_bare, left_bare = _bare(rest), _bare(left)
        if not rest_bare or (EXTRA.match(rest_bare) and not KEEP.search(rest_bare)):
            s = left                                    # "Title - Remastered 2009"
        elif KEEP.search(rest_bare) and not KEEP.search(left_bare):
            s = left + " " + rest                       # "Title - Live at Wembley": keep the whole
        else:
            s = rest                                    # "Artist - Title (...)"
    s = _strip_groups(s)
    s = _FEAT.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    s = _TAIL.sub("", s)
    s = _SPACES.sub(" ", s).strip()
    return s or (title or "").lower().strip()


def file_base(key):
    """file:<url-encoded path> -> the file name without extension (SongIndex.fileBase)."""
    path = unquote(key[5:].replace("+", "%2B"))
    base = path[path.rfind("/") + 1:]
    dot = base.rfind(".")
    return base[:dot] if dot > 0 else base


def file_folder(key):
    """file:<url-encoded path> -> the name of the folder the file is in."""
    path = unquote(key[5:].replace("+", "%2B"))
    path = path[:path.rfind("/")] if "/" in path else ""
    return path[path.rfind("/") + 1:]


def folder_named(e):
    """The entry is named by its file alone (track_identity's fallback): artist = the file's folder, title = the
    file name. Such an artist is a guess (a collection folder like "Music" names no one): it ranks a candidate when
    it agrees, it never rules one out."""
    for k in e.keys:
        if k.startswith("file:"):
            return e.artist == file_folder(k) and e.title == file_base(k)
    return False


def norm_key(key):
    if not key.startswith("file:"):
        return key
    return "file:" + unquote(key[5:].replace("+", "%2B"))


_ARTIST_SPLIT = re.compile(r"\s*(?:,|&|\+|/|;|\band\b|\bx\b|\bvs\.?|\bfeat\.?|\bft\.?|\bfeaturing\b|\bwith\b)\s*")


def artists(s):
    """Normalised artist names in a credit ("Stromae & Pomme", "A, B feat. C") -> {"stromae", "pomme"}."""
    out = []
    for a in _ARTIST_SPLIT.split((s or "").lower()):
        n = norm(a)
        if n and n not in out:
            out.append(n)
    return out


def artist_agrees(want, have):
    """Any reported artist equals a pack artist, or (both >= 4 chars) one contains the other."""
    for a in want:
        for b in have:
            if a == b or (len(a) >= 4 and len(b) >= 4 and (a in b or b in a)):
                return True
    return False


class Entry:
    __slots__ = ("pos", "artist", "title", "duration_s", "pack", "keys", "ref", "artists", "named")

    def __init__(self, pos, artist, title, duration_s, pack, keys, ref=None):
        self.pos, self.artist, self.title = pos, artist or "", title or ""
        self.duration_s, self.pack, self.keys, self.ref = float(duration_s or 0.0), pack, list(keys or ()), ref
        self.artists = []         # every credit: agreement ranks by these
        self.named = []           # the credits that can DISAGREE: not a folder name standing in for the artist

    def label(self):
        return f"{self.artist} - {self.title}"


class Match:
    __slots__ = ("entry", "via", "confident", "candidates")

    def __init__(self, entry, via, confident, candidates):
        self.entry, self.via, self.confident, self.candidates = entry, via, confident, candidates

    def __repr__(self):
        return (f"Match({self.entry.label() if self.entry else None!r}, via={self.via}, "
                f"confident={self.confident}, candidates={self.candidates})")


def contains_either(a, b):
    return len(a) >= 4 and len(b) >= 4 and (a in b or b in a)


def duration_ok(want_s, have_s):
    if not want_s or want_s <= 0 or not have_s or have_s <= 0:
        return True
    return abs(want_s - have_s) <= max(DURATION_TOL_S, DURATION_TOL_FRAC * want_s)


def duration_gap(want_s, have_s):
    """|want - have| when both are known, else infinity (a known, close length ranks first)."""
    if not want_s or want_s <= 0 or not have_s or have_s <= 0:
        return float("inf")
    return abs(want_s - have_s)


def _prefix(s):
    d = s.find(" - ")
    return s[:d] if d > 0 else ""


class NameIndex:
    """entries in index order (pos); build once, match many."""

    def __init__(self, entries):
        self.entries = list(entries)
        self.by_key, self.raw, self.clean = {}, {}, {}
        for e in self.entries:
            raw_names = [e.title, e.artist + e.title]
            clean_names = [clean_title(e.title), e.artist + clean_title(e.title)]
            credits = [e.artist, _prefix(e.title)]
            named = ([] if folder_named(e) else [e.artist]) + [_prefix(e.title)]
            for k in e.keys:
                self.by_key.setdefault(norm_key(k), e)
                if k.startswith("file:"):
                    base = file_base(k)
                    raw_names.append(base)
                    clean_names.append(clean_title(base))
                    dash = base.find(" - ")
                    if dash > 0:
                        raw_names.append(base[dash + 3:])
                        clean_names.append(clean_title(base[dash + 3:]))
                        credits.append(base[:dash])
                        named.append(base[:dash])
            for n in raw_names:
                self._add(self.raw, norm(n), e)
            for n in clean_names:
                self._add(self.clean, norm(n), e)
            for c in credits:
                for a in artists(c):
                    if a not in e.artists:
                        e.artists.append(a)
            for c in named:
                for a in artists(c):
                    if a not in e.named:
                        e.named.append(a)

    @staticmethod
    def _add(table, n, e):
        if not n:
            return
        lst = table.setdefault(n, [])
        if e not in lst:
            lst.append(e)

    def by_exact(self, key):
        return self.by_key.get(norm_key(key)) if key else None

    def title_agrees(self, e, artist, title):
        """names_include, or one cleaned title contains the other (>= 4 chars; SongIndex.titleAgrees)."""
        return self.names_include(e, artist, title) or contains_either(norm(clean_title(title)),
                                                                        norm(clean_title(e.title)))

    def names_include(self, e, artist, title):
        """The reported artist / title name this entry in the raw or the clean tier (SongIndex.namesInclude)."""
        a, c = artist or "", clean_title(title)
        return (any(e in self.raw.get(n, ()) for n in (norm(title), norm(a + title)) if n)
                or any(e in self.clean.get(n, ()) for n in (norm(c), norm(a + c)) if n))

    def _tier(self, table, names, duration_s, want, strict=False):
        """-> (best entry, distinct packs that could be it, artist-corroborated?)

        passing = every candidate of the name lists whose duration fits. The reported artist then narrows them to
        the ones it agrees with; with none agreeing and `strict` (the player REPORTED an artist), only packs that
        name no artist stay -- an artist that disagrees with every candidate is not this song (a cover, another
        recording; 2026-12-04). Among what is left: the closest duration, then index order (2026-12-04)."""
        passing = []
        for n in names:
            for e in table.get(n) or ():
                if duration_ok(duration_s, e.duration_s) and e not in passing:
                    passing.append(e)
        if not passing:
            return None, 0, False
        agree = [e for e in passing if artist_agrees(want, e.artists)] if want else []
        if agree:
            passing = agree
        elif strict:
            passing = [e for e in passing if not e.named]
            if not passing:
                return None, 0, False
        best = min(passing, key=lambda e: (duration_gap(duration_s, e.duration_s), e.pos))
        return best, len({e.pack for e in passing}), bool(agree)

    def match(self, artist, title, duration_s=0.0, media_id=None, key=None):
        """-> Match (entry None = no hit). key: an exact desktop key; media_id: a YT video id."""
        for k in ((key,) if key else ()) + (("yt:" + media_id,) if media_id else ()):
            e = self.by_exact(k)
            # a yt id names its own song only (SongIndex v148): the reported title must name it too
            if e is not None and (not k.startswith("yt:") or not title or self.title_agrees(e, artist, title)):
                return Match(e, "yt" if k.startswith("yt:") else "key", True, 1)
        if not title:
            return Match(None, None, False, 0)
        artist = artist or ""
        want = artists(artist)
        strict = bool(want)                          # the player reported an artist: it must not disagree
        for a in artists(_prefix(title)):            # "Gnarls Barkley - Crazy (...)": the title names the artist
            if a not in want:
                want.append(a)
        for via, table, t in (("name", self.raw, title), ("clean", self.clean, clean_title(title))):
            names = [n for n in [norm(t)] + ([norm(artist + t)] if artist else []) if n]
            best, n, agree = self._tier(table, names, duration_s, want, strict)
            if best is None:
                continue
            checked = bool(duration_s and duration_s > 0 and best.duration_s > 0)
            return Match(best, via, n == 1 and (checked or agree), n)
        return Match(None, None, False, 0)
