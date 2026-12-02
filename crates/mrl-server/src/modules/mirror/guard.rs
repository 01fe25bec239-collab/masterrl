//! Outbound calls to mirror targets: the host is resolved once, every address is checked,
//! and the client is pinned to the checked addresses (a DNS answer can't change between the
//! check and the call). No redirects, short timeouts, https unless the target allows its
//! own network.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

/// Why a target can't be called.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GuardError {
    /// The URL can't be used.
    #[error("the target URL can't be used: {0}")]
    Url(String),
    /// The host has no address, or DNS failed.
    #[error("the target's host could not be found: {0}")]
    Resolve(String),
    /// An address is private, loopback, link-local or otherwise not public.
    #[error("the target's host points to {0}, a private or local address; set allow_private_network for a server on your own network")]
    Private(IpAddr),
    /// The HTTP client could not be built.
    #[error("the HTTP client could not be set up: {0}")]
    Client(String),
}

/// True for addresses that only make sense inside a network or a machine.
pub fn is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => private_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return private_v4(v4);
            }
            let s = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local
                || (s[0] & 0xffc0) == 0xfe80 // link local
                || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
                || (s[0] == 0x0064 && s[1] == 0xff9b) // NAT64 to anything
                || v6 == Ipv6Addr::new(0, 0, 0, 0, 0, 0, 0, 1)
        }
    }
}

fn private_v4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_private()
        || v4.is_loopback()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || o[0] == 0
        || (o[0] == 100 && (o[1] & 0xc0) == 64) // shared address space (CGNAT)
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // IETF protocol assignments
        || (o[0] == 198 && (o[1] & 0xfe) == 18) // benchmarking
        || o[0] >= 240
}

/// A client for `url` pinned to its checked addresses.
pub async fn client(url: &str, allow_private: bool) -> Result<reqwest::Client, GuardError> {
    let u = url::Url::parse(url).map_err(|e| GuardError::Url(e.to_string()))?;
    match u.scheme() {
        "https" => {}
        "http" if allow_private => {}
        other => {
            return Err(GuardError::Url(format!(
                "{other} is not allowed; use https"
            )))
        }
    }
    let host = u
        .host_str()
        .ok_or_else(|| GuardError::Url("it has no host".into()))?
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_owned();
    let port = u.port_or_known_default().unwrap_or(443);
    let addrs: Vec<SocketAddr> = match host.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|e| GuardError::Resolve(e.to_string()))?
            .collect(),
    };
    if addrs.is_empty() {
        return Err(GuardError::Resolve(format!("{host} has no address")));
    }
    if !allow_private {
        if let Some(bad) = addrs.iter().map(SocketAddr::ip).find(|ip| is_private(*ip)) {
            return Err(GuardError::Private(bad));
        }
    }
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .https_only(!allow_private)
        .resolve_to_addrs(&host, &addrs)
        .build()
        .map_err(|e| GuardError::Client(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_and_private_addresses_are_refused() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.0.1",
            "::1",
            "fd00::1",
            "fe80::1",
            "::ffff:10.0.0.1",
            "64:ff9b::a00:1",
            "255.255.255.255",
            "224.0.0.1",
        ] {
            assert!(is_private(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"] {
            assert!(!is_private(ip.parse().unwrap()), "{ip}");
        }
    }

    #[tokio::test]
    async fn the_guard_refuses_before_any_connection() {
        let refused = client("https://127.0.0.1:9/x", false).await.err();
        assert!(
            matches!(refused, Some(GuardError::Private(_))),
            "{refused:?}"
        );
        let refused = client("https://[::1]/x", false).await.err();
        assert!(
            matches!(refused, Some(GuardError::Private(_))),
            "{refused:?}"
        );
        let refused = client("http://example.com", false).await.err();
        assert!(matches!(refused, Some(GuardError::Url(_))), "{refused:?}");
        assert!(client("file:///etc/passwd", true).await.is_err());
        assert!(
            client("http://127.0.0.1:9", true).await.is_ok(),
            "allowed for its own network"
        );
    }
}
