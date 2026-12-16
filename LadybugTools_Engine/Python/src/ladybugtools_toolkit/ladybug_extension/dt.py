"""Methods for manipulating Ladybug datetime objects."""

from datetime import datetime, timezone  # pylint: disable=E0401

from ladybug.dt import DateTime
from python_toolkit.bhom.analytics import bhom_analytics


@bhom_analytics()
def lb_datetime_to_datetime(lb_datetime: DateTime) -> datetime:
    """Convert a Ladybug DateTime object into a Python datetime object.

    Args:
        lb_datetime (DateTime):
            A Ladybug DateTime object.

    Returns:
        datetime:
            A Python datetime object.
    """
    # ladybug datetime subclasses datetime and therefore has the `tzinfo` property, but is unused in source code, so they are always datetime naive,
    # BHoM needs datetime aware, so we always return timezone aware datetimes set to UTC if the undelying object does not have it set.
    return datetime(
        year=lb_datetime.year,
        month=lb_datetime.month,
        day=lb_datetime.day,
        hour=lb_datetime.hour,
        minute=lb_datetime.minute,
        second=lb_datetime.second,
        tzinfo=lb_datetime.tzinfo or timezone.utc
    )


@bhom_analytics()
def lb_datetime_from_datetime(date_time: datetime) -> DateTime:
    """Convert a Python datetime object into a Ladybug DateTime object.

    Args:
        date_time (datetime):
            A Python datetime object.

    Returns:
        DateTime:
            A Ladybug DateTime object.
    """
    # ladybug datetimes are always timezone naive, convert input datetime to UTC and then create LB datetime to match expectations of previous method.
    # this allows us to treat LB datetimes as if they were UTC if they were created from this method.

    if date_time.tzinfo is not None:
        date_time = date_time.astimezone(timezone.utc)

    leap_year = (date_time.year % 4 == 0 and date_time.year % 100 != 0) or (
        date_time.year % 400 == 0
    )

    return DateTime(
        month=date_time.month,
        day=date_time.day,
        hour=date_time.hour,
        minute=date_time.minute,
        leap_year=leap_year
    )
