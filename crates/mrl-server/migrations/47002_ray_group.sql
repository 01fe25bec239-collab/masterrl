-- Both launch builders must recover the same credential until the start barrier commits.
ALTER TABLE trainer_gangs ADD COLUMN ray_token text;

-- A failed preparation can end without ever opening the start barrier.
CREATE FUNCTION clear_pending_ray_token() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE trainer_gangs SET ray_token = NULL
        WHERE attempt_id = NEW.id AND ray_token IS NOT NULL;
    RETURN NEW;
END
$$;
CREATE TRIGGER clear_pending_ray_token AFTER UPDATE OF state ON job_attempts
    FOR EACH ROW WHEN (OLD.state = 'PENDING' AND NEW.state <> 'PENDING')
    EXECUTE FUNCTION clear_pending_ray_token();
