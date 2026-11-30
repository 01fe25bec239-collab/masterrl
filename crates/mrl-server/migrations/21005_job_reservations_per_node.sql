DROP INDEX one_usable_reservation_per_job;
CREATE UNIQUE INDEX one_usable_reservation_per_job ON resource_reservations (job_id, node_id)
  WHERE state IN ('HELD','ACTIVE','RELEASING');
