"""Unit tests for database models and relationships."""

from voxcpm_tts_server.database import ApiKey, Generation, User, Voice


def test_user_creation(db):
    user = User(email="model@example.com", hashed_password="x", role="user")
    db.add(user)
    db.commit()
    db.refresh(user)
    assert user.id is not None
    assert user.role == "user"


def test_api_key_relationship(db):
    user = User(email="key@example.com", hashed_password="x")
    db.add(user)
    db.commit()

    key = ApiKey(user_id=user.id, key_hash="abc", prefix="abc")
    db.add(key)
    db.commit()

    assert len(user.api_keys) == 1
    assert user.api_keys[0].user_id == user.id


def test_voice_and_generation(db):
    user = User(email="voice@example.com", hashed_password="x")
    db.add(user)
    db.commit()

    voice = Voice(
        user_id=user.id,
        name="Test Voice",
        audio_path="/tmp/test.wav",
        sample_rate=48000,
        duration_ms=1200,
    )
    db.add(voice)
    db.commit()

    gen = Generation(
        user_id=user.id,
        voice_id=voice.id,
        input_text="hello",
        audio_path="/tmp/gen.wav",
        duration_ms=800,
    )
    db.add(gen)
    db.commit()

    assert voice in user.voices
    assert gen in user.generations
    assert gen.voice.id == voice.id
