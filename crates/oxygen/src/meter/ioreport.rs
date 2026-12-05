//! IOReport: the system's own energy counters (Spec §10, HC-1).
//!
//! IOReport is an undocumented system library. It is used for measurement only, and the declarations below
//! are this project's own (nothing links a third-party wrapper). Every failure is a typed [`Unavailable`], so
//! the engine keeps generating without power figures (Spec §10).

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2_core_foundation::{CFArray, CFDictionary, CFMutableDictionary, CFRetained, CFString};

use super::{ChannelEnergy, EnergySource, Unavailable};

#[link(name = "IOReport", kind = "dylib")]
unsafe extern "C" {
    fn IOReportCopyChannelsInGroup(
        group: *const CFString,
        subgroup: *const CFString,
        a: u64,
        b: u64,
        c: u64,
    ) -> *mut CFMutableDictionary;
    fn IOReportCopyAllChannels(a: u64, b: u64) -> *mut CFMutableDictionary;
    fn IOReportMergeChannels(a: *mut CFMutableDictionary, b: *mut CFMutableDictionary, c: *const c_void);
    fn IOReportCreateSubscription(
        allocator: *const c_void,
        desired: *mut CFMutableDictionary,
        subscribed: *mut *mut CFMutableDictionary,
        channel_id: u64,
        flags: *const c_void,
    ) -> *mut c_void;
    fn IOReportCreateSamples(
        subscription: *mut c_void,
        subscribed: *mut CFMutableDictionary,
        flags: *const c_void,
    ) -> *mut CFDictionary;
    fn IOReportCreateSamplesDelta(
        previous: *const CFDictionary,
        current: *const CFDictionary,
        flags: *const c_void,
    ) -> *mut CFDictionary;
    fn IOReportChannelGetChannelName(item: *const CFDictionary) -> *const CFString;
    fn IOReportChannelGetGroup(item: *const CFDictionary) -> *const CFString;
    fn IOReportChannelGetSubGroup(item: *const CFDictionary) -> *const CFString;
    fn IOReportChannelGetUnitLabel(item: *const CFDictionary) -> *const CFString;
    fn IOReportSimpleGetIntegerValue(item: *const CFDictionary, index: i32) -> i64;
}

/// A subscription to the "Energy Model" group.
pub struct IoReportSource {
    subscription: NonNull<c_void>,
    channels: CFRetained<CFMutableDictionary>,
    /// The sample taken by `start`.
    first: Option<CFRetained<CFDictionary>>,
    all_units: bool,
}

// SAFETY: the subscription and the dictionaries are only touched by the thread that owns this value (the
// meter is moved to one thread and never shared); IOReport's own calls are thread-safe on one subscription.
unsafe impl Send for IoReportSource {}

impl IoReportSource {
    /// Subscribe to the energy counters, as the ordinary user.
    pub fn new() -> Result<Self, Unavailable> {
        Self::for_group(Some("Energy Model"))
    }

    /// A subscription to one group, or to every channel (`None`; for the spike that maps what is reported).
    pub fn for_groups(groups: &[&str]) -> Result<Self, Unavailable> {
        let mut merged: Option<CFRetained<CFMutableDictionary>> = None;
        for g in groups {
            let g = CFString::from_str(g);
            // SAFETY: as in `for_group`: live CFString, null subgroup, Copy rule.
            let raw = unsafe { IOReportCopyChannelsInGroup(&*g, std::ptr::null(), 0, 0, 0) };
            let Some(raw) = NonNull::new(raw) else { continue };
            // SAFETY: Copy rule, one owned reference.
            let one = unsafe { CFRetained::from_raw(raw) };
            match &merged {
                None => merged = Some(one),
                Some(m) => unsafe {
                    // SAFETY: both dictionaries are live and mutable; the merge adds `one`'s channels to `m`.
                    IOReportMergeChannels(CFRetained::as_ptr(m).as_ptr(), CFRetained::as_ptr(&one).as_ptr(), std::ptr::null())
                },
            }
        }
        Self::from_desired(merged.ok_or_else(|| Unavailable::new("no channels"))?, false)
    }

    pub fn for_group(group: Option<&str>) -> Result<Self, Unavailable> {
        // SAFETY: the group string, when there is one, is a live CFString; a null subgroup means every
        // subgroup; the calls follow the Create/Copy rule, so the result (if non-null) is owned by us.
        let raw = unsafe {
            match group {
                Some(g) => {
                    let g = CFString::from_str(g);
                    IOReportCopyChannelsInGroup(&*g, std::ptr::null(), 0, 0, 0)
                }
                None => IOReportCopyAllChannels(0, 0),
            }
        };
        let desired = NonNull::new(raw).ok_or_else(|| Unavailable::new("IOReport has no Energy Model channels"))?;
        // SAFETY: `desired` came from a Copy call, so we own one reference.
        let desired = unsafe { CFRetained::from_raw(desired) };
        Self::from_desired(desired, group.is_none())
    }

    fn from_desired(desired: CFRetained<CFMutableDictionary>, all_units: bool) -> Result<Self, Unavailable> {
        let mut subscribed: *mut CFMutableDictionary = std::ptr::null_mut();
        // SAFETY: `desired` is live; `subscribed` is a valid out-pointer; the allocator and flags are null,
        // which the function accepts. The returned subscription follows the Create rule.
        let subscription = unsafe {
            IOReportCreateSubscription(
                std::ptr::null(),
                CFRetained::as_ptr(&desired).as_ptr(),
                &mut subscribed,
                0,
                std::ptr::null(),
            )
        };
        let subscription =
            NonNull::new(subscription).ok_or_else(|| Unavailable::new("IOReport refused the subscription"))?;
        let subscribed = NonNull::new(subscribed).ok_or_else(|| Unavailable::new("IOReport returned no channels"))?;
        // SAFETY: the out-parameter is a Create-rule result, so we own one reference.
        let channels = unsafe { CFRetained::from_raw(subscribed) };
        Ok(Self { subscription, channels, first: None, all_units })
    }

    fn sample(&self) -> Result<CFRetained<CFDictionary>, Unavailable> {
        // SAFETY: the subscription and its channels are live for the life of `self`; Create rule on return.
        let raw = unsafe {
            IOReportCreateSamples(
                self.subscription.as_ptr(),
                CFRetained::as_ptr(&self.channels).as_ptr(),
                std::ptr::null(),
            )
        };
        let raw = NonNull::new(raw).ok_or_else(|| Unavailable::new("IOReport returned no sample"))?;
        // SAFETY: Create rule, so one owned reference.
        Ok(unsafe { CFRetained::from_raw(raw) })
    }
}

impl EnergySource for IoReportSource {
    fn start(&mut self) -> Result<(), Unavailable> {
        self.first = Some(self.sample()?);
        Ok(())
    }

    fn stop(&mut self) -> Result<Vec<ChannelEnergy>, Unavailable> {
        let first = self.first.take().ok_or_else(|| Unavailable::new("the meter was not started"))?;
        let second = self.sample()?;
        // SAFETY: both samples are live dictionaries; Create rule on return.
        let delta = unsafe { IOReportCreateSamplesDelta(&*first, &*second, std::ptr::null()) };
        let delta = NonNull::new(delta).ok_or_else(|| Unavailable::new("IOReport returned no delta"))?;
        // SAFETY: Create rule, one owned reference.
        let delta = unsafe { CFRetained::from_raw(delta) };
        let key = CFString::from_static_str("IOReportChannels");
        // SAFETY: the key is a CFString and the value under it, when present, is a CFArray of dictionaries
        // (the layout IOReport documents by use); `get_unchecked` only reads.
        let items: &CFArray<CFDictionary> = unsafe {
            let typed: &CFDictionary<CFString, CFArray<CFDictionary>> = &*(&*delta as *const CFDictionary as *const _);
            typed.get_unchecked(&key).ok_or_else(|| Unavailable::new("IOReport delta has no channels"))?
        };
        let mut out = Vec::new();
        for item in items.iter() {
            // SAFETY: `item` is a live channel dictionary; the name and unit strings are borrowed from it
            // and copied at once, and `IOReportSimpleGetIntegerValue` only reads the item.
            let (group, subgroup, name, unit, value) = unsafe {
                let p = &*item as *const CFDictionary;
                let name = IOReportChannelGetChannelName(p);
                let unit = IOReportChannelGetUnitLabel(p);
                if name.is_null() {
                    continue;
                }
                let unit = if unit.is_null() { String::new() } else { (*unit).to_string() };
                let text = |s: *const CFString| if s.is_null() { String::new() } else { (*s).to_string() };
                (
                    text(IOReportChannelGetGroup(p)),
                    text(IOReportChannelGetSubGroup(p)),
                    (*name).to_string(),
                    unit,
                    IOReportSimpleGetIntegerValue(p, 0),
                )
            };
            let scale = match unit.trim() {
                "mJ" => 1e-3,
                "uJ" => 1e-6,
                "nJ" => 1e-9,
                "J" => 1.0,
                _ if self.all_units => 1.0, // the spike keeps every unit as it is
                _ => continue, // not an energy channel (Spec §10 reads energy only)
            };
            out.push(ChannelEnergy { group, subgroup, unit, name, joules: value as f64 * scale });
        }
        if out.is_empty() {
            return Err(Unavailable::new("IOReport reported no energy channels"));
        }
        Ok(out)
    }
}
