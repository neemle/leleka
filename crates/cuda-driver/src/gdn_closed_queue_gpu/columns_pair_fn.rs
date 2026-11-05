//! Moved out of the parent module by STRA-338: fn columns_pair, fn compare, fn clean_pair, fn refusal_case, fn refuse.

#[allow(unused_imports)]
use super::*;


/// Retained-row QKV must match the original sequence over the same row bit for
/// bit; non-finite words in OTHER rows must not matter, in the used row they
/// must refuse at the first stage.
#[allow(clippy::too_many_arguments)] // Test case selectors, not caller geometry.
pub(super) fn columns_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    salt: usize,
    tokens: usize,
    used: usize,
    poison_used: bool,
    poison_other: bool,
    report: &mut Report,
) -> Result<()> {
    let nan = f32::from_bits(0x7fc0_0001);
    let mut image = column_image(salt, tokens, used);
    if poison_used {
        image[used * CHANNELS + 17] = nan;
    }
    if poison_other {
        let other = (used + 1) % tokens;
        image[other * CHANNELS + 3] = nan;
    }
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let columns = upload(context, &image)?;
    let operation = (|| {
        scalar(context, &mut old)?;
        let expected = old.products()?;
        let completion = queued_columns(queue, &actual, &columns, used)?;
        report.guards += 1;
        if poison_used {
            if completion.numerical_refusal() == Some(GdnQueueStage::Qkv) {
                report.refusals += 1;
            } else {
                report.differences += 1;
            }
            return Ok(());
        }
        let history = completion
            .into_next_history()
            .map_err(|_| Error::InvalidDriverValue("unexpected GDN column refusal"))?;
        let found = actual.products()?;
        compare(&expected, &found, report);
        if bytes(&history) != found[0] {
            report.differences += 1;
        }
        report.rows += 1;
        Ok(())
    })();
    combine(
        combine(combine(operation, old.release()), actual.release()),
        columns.release(),
    )
}

pub(super) fn compare(old: &[Vec<u8>], actual: &[Vec<u8>], report: &mut Report) {
    assert_eq!(old.len(), actual.len());
    for (a, b) in old.iter().zip(actual) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            report.words += 1;
            report.differences += usize::from(x != y);
        }
    }
}

/// A clean row on the SAME queue must match the original sequence bit for bit.
pub(super) fn clean_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    salt: usize,
    report: &mut Report,
) -> Result<()> {
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let operation = (|| {
        scalar(context, &mut old)?;
        let expected = old.products()?;
        let completion = queued(queue, &actual)?;
        if completion.numerical_refusal().is_some() {
            return Err(Error::InvalidDriverValue("unexpected GDN row refusal"));
        }
        let history = completion
            .into_next_history()
            .map_err(|_| Error::InvalidDriverValue("missing GDN next history"))?;
        let found = actual.products()?;
        compare(&expected, &found, report);
        // The fetched canonical history is exactly the next-history owner.
        if bytes(&history) != found[0] {
            report.differences += 1;
        }
        report.rows += 1;
        Ok(())
    })();
    combine(combine(operation, old.release()), actual.release())
}

pub(super) fn refusal_case(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    poison: Poison,
    expected: GdnQueueStage,
    report: &mut Report,
) -> Result<()> {
    let row = Row::new(context, 5, poison)?;
    let operation = (|| {
        let completion = queued(queue, &row)?;
        report.guards += 1;
        if completion.numerical_refusal() != Some(expected)
            || completion.into_next_history().err() != Some(expected)
        {
            report.differences += 1;
        } else {
            report.refusals += 1;
        }
        Ok(())
    })();
    combine(operation, row.release())
}

pub(super) fn refuse<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.differences += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}
